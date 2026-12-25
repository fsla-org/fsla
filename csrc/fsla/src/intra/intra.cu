// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The intra's entry: its operands checked, its arm selected and launched (docs/specs/kernels/intra/blackwell.md).
#include "intra/api.cuh"

#include <algorithm>
#include <cmath>
#include <limits>

#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/atoms/mma.cuh"
#include "common/select.cuh"
#include "common/tensor_map.cuh"
#include "intra/blackwell/launch.cuh"
#include "intra_selection.inc"
#include "plan/environment.h"
#include "plan/prefill/contract.h"
#include "plan/prefill_arms.h"

namespace fsla::intra {

FSLA_DEFINE_ARM_SET(IntraArmSet, INTRA);

std::vector<std::vector<std::int64_t>> arms() { return IntraArmSet::rows(); }

void dispatch(const plan::IntraArm& arm, const blackwell::Arguments& args, std::int64_t batch,
              bool dependent, cudaStream_t stream) {
  arm_switch<IntraArmSet>(
      {arm.channels, arm.depth, arm.widest, arm.window, arm.stamp}, [&](auto key) {
        using Row = decltype(key);
        const auto status =
            blackwell::launch<Row::values[0], Row::values[1], Row::values[2], Row::values[3],
                              Row::values[4]>(args, batch, dependent, stream);
        STD_TORCH_CHECK(status == cudaSuccess, "intra launch failed: ", cudaGetErrorString(status));
      });
}

namespace {

using I64 = std::int64_t;
using Layout = plan::IntraLayout;

struct Operand {
  std::uintptr_t begin, end;
  const char* name;

  void disjoint(const Operand& other) const {
    STD_TORCH_CHECK(end <= other.begin || other.end <= begin, name, " overlaps ", other.name);
  }
};

Operand operand(const Tensor& tensor, int device, Dtype dtype, Shape expected, const char* name,
                std::size_t alignment = alignof(uint4)) {
  check_operand(tensor, dtype, device, name);
  const auto dims = tensor.sizes();
  STD_TORCH_CHECK(
      dims.size() == expected.size() && std::equal(dims.begin(), dims.end(), expected.begin()),
      name, " needs ", shape(expected), ", got ", shape(dims));
  const auto begin = reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr());
  STD_TORCH_CHECK(begin % alignment == 0, name, " requires ", alignment, "-byte alignment");
  return {begin, begin + tensor.numel() * tensor.element_size(), name};
}

//: Both panels of a wide write tile share a map. The issuer takes its stride and swizzle from the same width.
template <int Panel>
void write_panel(blackwell::Arguments& args, int level, I64 rows) {
  constexpr auto swizzle = Panel == blackwell::kPanelDigits       ? CU_TENSOR_MAP_SWIZZLE_128B
                           : Panel == blackwell::kPanelDigits / 2 ? CU_TENSOR_MAP_SWIZZLE_64B
                                                                  : CU_TENSOR_MAP_SWIZZLE_32B;
  encode_map_3d(args.write_map[level], CU_TENSOR_MAP_DATA_TYPE_UINT8, sizeof(std::uint8_t),
                const_cast<std::uint8_t*>(args.write[level]), args.widths[level], rows, 1, Panel,
                Layout::kWriteTile, swizzle);
  args.level[level].upper = ops::MatrixDescriptor::k_panel<Panel>(0).value >> 32;
}

}  // namespace

void run(Tensor num, Tensor den, std::vector<Tensor> read, std::vector<Tensor> write,
         Tensor write_factor, Tensor read_factor, Tensor values, std::vector<I64> descriptor,
         bool dependent) {
  check_arch_table();
  STD_TORCH_CHECK(values.is_cuda(), "intra values must be CUDA");
  const auto device = values.get_device_index();
  const DeviceGuard guard(device);
  const auto facts = plan::checked_descriptor<plan::prefill::Kernel>(descriptor, device, "intra");
  const auto call = plan::intra_call(facts);
  const int levels = call.levels;
  STD_TORCH_CHECK(levels && read.size() == levels && write.size() == levels,
                  "intra needs read and write digits for each level");
  STD_TORCH_CHECK(call.tokens > 0 && call.tokens % Layout::kWriteTile == 0,
                  "intra takes whole 64-token row tiles");
  const auto dims = values.sizes();
  STD_TORCH_CHECK(dims.size() == 4 && dims[0] > 0 && dims[2] > 0 && call.batch_terms % dims[0] == 0,
                  "intra values need [batch, tokens, write heads, d_v]");
  const auto batch = dims[0], heads = dims[2], term_planes = call.batch_terms / batch;
  STD_TORCH_CHECK(term_planes % heads == 0 && term_planes >= heads,
                  "intra needs a whole number of read terms per head");
  STD_TORCH_CHECK(batch * term_planes * call.tokens <= std::numeric_limits<int>::max(),
                  "intra token rows exceed the index range");

  blackwell::Arguments args{};
  args.tokens = call.tokens;
  args.channels = call.channels;
  args.read_terms = static_cast<int>(term_planes / heads);
  args.heads = static_cast<int>(heads);
  args.levels = levels;
  //: the read digits' unit, rounded once; the writer factor carries the write digits'
  args.unit = static_cast<float>(std::pow(Layout::kDigitMost, -levels));
  const auto numerator =
      operand(num, device, Dtype::Float, {batch, heads, call.tokens, call.channels}, "intra num");
  const auto mass = operand(den, device, Dtype::Float, {batch, heads, call.tokens}, "intra den");
  numerator.disjoint(mass);
  const auto input = [&](const Tensor& tensor, Dtype dtype, Shape expected, const char* name,
                         std::size_t alignment = alignof(uint4)) {
    const auto range = operand(tensor, device, dtype, expected, name, alignment);
    numerator.disjoint(range);
    mass.disjoint(range);
  };
  input(values, Dtype::BFloat16, {batch, call.tokens, heads, call.channels}, "intra values");
  input(write_factor, Dtype::Float, {batch, heads, call.tokens}, "intra writer factor");
  input(read_factor, Dtype::Float, {batch, term_planes, call.tokens}, "intra term factor");
  //: a box is one head's 64-channel slice of a write tile, zeros past the value width
  encode_map_3d(args.values_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, sizeof(__nv_bfloat16),
                const_cast<void*>(values.const_data_ptr()), call.channels, heads,
                batch * call.tokens, Layout::kSliceChannels, 1, CU_TENSOR_MAP_SWIZZLE_128B,
                Layout::kWriteTile);
  args.values = static_cast<const __nv_bfloat16*>(values.const_data_ptr());
  args.write_factor = write_factor.const_data_ptr<float>();
  args.read_factor = read_factor.const_data_ptr<float>();
  args.num = num.mutable_data_ptr<float>();
  args.den = den.mutable_data_ptr<float>();
  const I64 rows = batch * heads * call.tokens;
  for (int i = 0; i < levels; ++i) {
    const int width = call.widths[i];
    args.widths[i] = width;
    input(read[i], Dtype::Byte, {batch, term_planes, call.tokens, width}, "intra read",
          kRoutingAlignment);
    input(write[i], Dtype::Byte, {batch, heads, call.tokens, width}, "intra write",
          kRoutingAlignment);
    args.read[i] = read[i].const_data_ptr<std::uint8_t>();
    args.write[i] = write[i].const_data_ptr<std::uint8_t>();
    if (width == Layout::kBlockDigits)
      args.level[i].upper = ops::MatrixDescriptor::k_planes(0, 0).value >> 32;
    else if (width == blackwell::kPanelDigits / 4)
      write_panel<blackwell::kPanelDigits / 4>(args, i, rows);
    else if (width == blackwell::kPanelDigits / 2)
      write_panel<blackwell::kPanelDigits / 2>(args, i, rows);
    else
      write_panel<blackwell::kPanelDigits>(args, i, rows);
  }
  dispatch(call.arm, args, batch, dependent, current_stream(device));
}

}  // namespace fsla::intra
