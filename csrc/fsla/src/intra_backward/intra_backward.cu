// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#include "intra_backward/api.cuh"

#include <algorithm>
#include <limits>

#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/select.cuh"
#include "common/tensor_map.cuh"
#include "intra_backward/blackwell/launch.cuh"
#include "intra_backward_selection.inc"
#include "plan/environment.h"
#include "plan/prefill_backward/contract.h"
#include "plan/prefill_backward_arms.h"

namespace fsla::intra_backward {

FSLA_DEFINE_ARM_SET(IntraBackwardArmSet, INTRA_BACKWARD);

std::vector<std::vector<std::int64_t>> arms() { return IntraBackwardArmSet::rows(); }

namespace {
using Index = std::int64_t;
using Call = plan::PullbackCall;

struct Span {
  std::uintptr_t begin, end;
  const char* name;

  void disjoint(Span other) const {
    STD_TORCH_CHECK(end <= other.begin || other.end <= begin, name, " overlaps ", other.name);
  }
};

Span check(const Tensor& tensor, int device, Dtype dtype, Shape dims, const char* name,
           std::size_t alignment = alignof(uint4)) {
  check_operand(tensor, dtype, device, name);
  const auto actual = tensor.sizes();
  STD_TORCH_CHECK(
      actual.size() == dims.size() && std::equal(dims.begin(), dims.end(), actual.begin()), name,
      " needs ", shape(dims));
  const auto base = reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr());
  STD_TORCH_CHECK(base % alignment == 0, name, " has insufficient alignment");
  const std::size_t item = dtype == Dtype::Byte ? 1 : dtype == Dtype::BFloat16 ? 2 : 4;
  STD_TORCH_CHECK(static_cast<std::uint64_t>(tensor.numel())
                      <= (std::numeric_limits<std::uintptr_t>::max() - base) / item,
                  name, " span is too large");
  return {base, base + item * tensor.numel(), name};
}

Call select(Index device, const std::vector<Index>& widths, const std::vector<Index>& descriptor) {
  STD_TORCH_CHECK(device >= 0 && device <= std::numeric_limits<int>::max(),
                  "invalid intra backward device");
  const auto facts = plan::checked_descriptor<plan::prefill_backward::Kernel>(
      descriptor, static_cast<int>(device), "intra_backward");
  const auto call = plan::pullback_call(facts);
  const auto& s = call.shape;
  STD_TORCH_CHECK(
      call.logical > 0
          && plan::padded_rows(call.logical, plan::IntraLayout::kWriteTile) == call.tokens
          && s.channels % 8 == 0 && call.count % s.terms == 0
          && (call.count / s.terms) % call.heads == 0
          && plan::token_rows_fit(call.count, call.tokens),
      "intra backward needs complete writers and valid physical rows");
  STD_TORCH_CHECK(widths.size() == s.levels, "intra backward needs one logical width per level");
  for (int i = 0; i < s.levels; ++i) {
    STD_TORCH_CHECK(
        widths[i] > 0 && widths[i] <= s.widths[i]
            && (s.widths[i] == plan::IntraLayout::kBlockDigits || widths[i] > s.widths[i] / 2),
        "intra backward logical width does not match aligned digits");
  }
  return call;
}
}  // namespace

std::vector<Index> bytes(Index device, std::vector<Index> masked, std::vector<Index> widths,
                         std::vector<Index> descriptor, std::optional<Index> allowance) {
  STD_TORCH_CHECK(!allowance || *allowance >= 0, "negative workspace allowance");
  const auto call = select(device, widths, descriptor);
  const auto limit = 1 << call.shape.levels;
  STD_TORCH_CHECK(masked.size() == 2 && masked[0] >= 0 && masked[0] < limit && masked[1] >= 0
                      && masked[1] < limit,
                  "intra backward needs read and write maskable level bits");
  return {0, 1};
}

void run(std::vector<Tensor> read, std::vector<Tensor> write, std::vector<Tensor> read_scale,
         std::vector<Tensor> write_scale, std::vector<Tensor> masks, std::vector<Index> slots,
         std::vector<Index> widths, Tensor density, Tensor values, Tensor dy, Tensor r, Tensor dd,
         std::vector<Tensor> d_read, std::vector<Tensor> d_write, Tensor d_values, Tensor scratch,
         std::vector<Index> descriptor) {
  const auto device = check_arch_table(values, "intra backward values");
  const DeviceGuard guard(device);
  const auto& card = card_of(device);
  const auto call = select(device, widths, descriptor);
  const auto& s = call.shape;
  const int writers = call.count / s.terms, b = writers / call.heads, h = call.heads,
            t = call.tokens, c = s.channels;
  constexpr auto kWindow = plan::CarryBlock::kWindow;
  const auto grid = plan::intra_backward::fit(s, call.logical, writers, kWindow, card.sms,
                                              card.traits.caps.smem_per_cta_optin);
  STD_TORCH_CHECK(grid.ctas, "intra backward could not place the selected rows");
  const auto depth = static_cast<std::size_t>(s.levels);
  STD_TORCH_CHECK(read.size() == depth && write.size() == depth && read_scale.size() == depth
                      && write_scale.size() == depth && d_read.size() == depth
                      && d_write.size() == depth,
                  "intra backward needs one operand per level");
  check_operand(scratch, Dtype::Byte, device, "intra backward scratch");
  STD_TORCH_CHECK(scratch.sizes().size() == 1 && scratch.numel() == 0,
                  "intra backward needs empty scratch");

  blackwell::Arguments args{};
  args.tokens = t;
  args.logical = call.logical;
  args.heads = RowDivisor::of(h);
  args.window = kWindow;
  blackwell::bind_layout(args, s, grid);
  std::vector<Span> outputs;
  auto output = [&](Tensor& plane, Shape dims, const char* name) {
    const auto span = check(plane, device, Dtype::Float, dims, name);
    for (const auto prev : outputs) span.disjoint(prev);
    outputs.push_back(span);
    return plane.mutable_data_ptr<float>();
  };
  args.d_values = output(d_values, {b, t, h, c}, "d_values");
  for (int i = 0; i < s.levels; ++i) {
    args.widths[i] = static_cast<int>(widths[i]);
    args.d_read[i] = output(d_read[i], {b, h * s.terms, t, s.widths[i]}, "d_read");
    args.d_write[i] = output(d_write[i], {b, h, t, s.widths[i]}, "d_write");
  }
  auto input = [&](const Tensor& plane, Dtype dtype, Shape dims, const char* name,
                   std::size_t alignment = alignof(uint4)) {
    const auto in = check(plane, device, dtype, dims, name, alignment);
    for (const auto out : outputs) out.disjoint(in);
  };
  input(density, Dtype::Byte, {b, h, s.terms + 1, s.levels}, "density", 1);
  input(values, Dtype::BFloat16, {b, t, h, c}, "values");
  input(dy, Dtype::BFloat16, {b, t, h, c}, "dy");
  input(r, Dtype::Float, {b, h, t}, "r");
  input(dd, Dtype::Float, {b, h, t}, "dd");
  args.inverse = r.const_data_ptr<float>();
  args.dd = dd.const_data_ptr<float>();
  STD_TORCH_CHECK(masks.size() == slots.size() && slots.size() <= std::size(args.masks),
                  "intra backward needs unique mask slots");
  constexpr int kLevels = plan::IntraLayout::kMaxLevels;
  for (std::size_t m = 0; m < masks.size(); ++m) {
    const auto slot = slots[m];
    STD_TORCH_CHECK(slot >= 0 && slot < (s.terms + 1) * kLevels && slot % kLevels < s.levels
                        && !args.masks[slot],
                    "invalid intra backward mask slot");
    input(masks[m], Dtype::Int, {b, h, t / 32, s.widths[slot % kLevels]}, "mask");
    args.masks[slot] = masks[m].const_data_ptr<std::int32_t>();
  }
  auto side = [&](blackwell::Routing& routing, const auto& digits, const auto& scales, int planes) {
    for (int i = 0; i < s.levels; ++i) {
      const auto width = s.widths[i];
      input(digits[i], Dtype::Byte, {b, planes, t, width}, "digits", kRoutingAlignment);
      input(scales[i], Dtype::Float, {b, planes, t}, "scales");
      routing.digits[i] = digits[i].template const_data_ptr<std::uint8_t>();
      routing.scales[i] = scales[i].template const_data_ptr<float>();
      if (width == plan::IntraLayout::kBlockDigits) continue;
      const auto span = std::min(width, plan::IntraLayout::kLineBytes);
      const auto mode = span == plan::IntraLayout::kLineBytes       ? CU_TENSOR_MAP_SWIZZLE_128B
                        : span == plan::IntraLayout::kLineBytes / 2 ? CU_TENSOR_MAP_SWIZZLE_64B
                                                                    : CU_TENSOR_MAP_SWIZZLE_32B;
      encode_map_3d(routing.map[i].data, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1,
                    const_cast<std::uint8_t*>(routing.digits[i]), width, b * planes * t, 1, span,
                    blackwell::kPanel, mode);
    }
  };
  side(args.read, read, read_scale, h * s.terms);
  side(args.write, write, write_scale, h);
  auto vector_map = [&](blackwell::Map& map, Tensor& source, int rows) {
    encode_map_3d(map.data, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, sizeof(__nv_bfloat16),
                  const_cast<void*>(source.const_data_ptr()), c, h, b * t, 8, 1,
                  CU_TENSOR_MAP_SWIZZLE_NONE, rows);
  };
  vector_map(args.owner_dy, dy, blackwell::kRows);
  vector_map(args.owner_v, values, blackwell::kRows);
  vector_map(args.stream_dy, dy, blackwell::kPanel);
  vector_map(args.stream_v, values, blackwell::kPanel);
  arm_switch<IntraBackwardArmSet>({call.arm[0], call.arm[1], call.arm[2]}, [&](auto key) {
    using Row = decltype(key);
    FSLA_CUDA_CHECK((blackwell::launch<Row::values[0], Row::values[1], Row::values[2]>(
        args, current_stream(device))));
  });
}

}  // namespace fsla::intra_backward
