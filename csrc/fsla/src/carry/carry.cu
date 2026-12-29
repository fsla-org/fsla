// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The compiled carry arms and the descriptor that selects one (docs/specs/kernels/carry/blackwell.md).
#include "carry/api.cuh"

#include <algorithm>
#include <bit>

#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/mask_supply.cuh"
#include "carry_plan/api.cuh"
#include "carry_plan/blackwell/launch.cuh"
#include "common/arch_runtime.cuh"
#include "common/select.cuh"
#include "common/state_page.cuh"
#include "plan/environment.h"
#include "plan/prefill/contract.h"
#include "common/tensor_map.cuh"
#include "common/torch_seam.cuh"
#include "carry_selection.inc"
#include "common/arm_switch.cuh"
#include "plan/prefill_arms.h"
#include "plan/produce_layout.h"

namespace fsla::carry {

FSLA_DEFINE_ARM_SET(CarryArmSet, CARRY);

std::vector<std::vector<std::int64_t>> arms() { return CarryArmSet::rows(); }

unsigned cluster_width(const plan::CarryCall& call, std::int64_t writers, int sms) {
  const auto per_writer = call.boxes_per_writer();
  STD_TORCH_CHECK(call.grid_fits(writers), "carry cluster grid exceeds the launch range");
  const auto boxes = static_cast<unsigned>(writers * per_writer);
  const auto blocks = std::int64_t{boxes} * call.slices();
  const auto waves = (blocks + sms - 1) / sms;
  unsigned chosen = 1;
  const auto arm = call.arm;
  arm_switch<CarryArmSet>({arm.levels, arm.share, arm.window, 0}, [&](auto key) {
    using Row = decltype(key);
    for (unsigned width = plan::CarryBlock::kMaxCluster; width > 1; width /= 2) {
      if (per_writer % width) continue;
      int resident = 0;
      FSLA_CUDA_CHECK(
          (blackwell::capacity<Row::values[0], Row::values[1], Row::values[2], Row::values[3]>(
              boxes, call.slices(), width, &resident)));
      if (resident > 0 && waves * resident * width >= blocks) {
        chosen = width;
        break;
      }
    }
  });
  return chosen;
}

void blackwell::DigitMaps::encode(unsigned level, void* base, unsigned width, std::uint64_t rows,
                                  bool read) {
  constexpr auto line = plan::CarryLayout::kUnit;
  //: FIXED by the shared routing tensor alignment contract.
  STD_TORCH_CHECK(base && reinterpret_cast<std::uintptr_t>(base) % kRoutingAlignment == 0,
                  "carry digit tensor requires a 128-byte aligned base");
  STD_TORCH_CHECK(width >= line && width <= line * plan::CarryLayout::kMaxDigitLines
                      && (width & (width - 1)) == 0,
                  "carry digit tensor requires an aligned power-of-two width");
  STD_TORCH_CHECK(rows && rows - 1 <= INT32_MAX, "carry digit row exceeds signed coordinates");
  const cuuint64_t dims[]{width, rows}, stride[]{width};
  const cuuint32_t steps[]{1, 1};
  const auto encode_box = [&](CUtensorMap& map, unsigned bytes, unsigned count) {
    const cuuint32_t box[]{bytes, count};
    const auto result =
        tensor_map_encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, stride, box, steps,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    STD_TORCH_CHECK(result == CUDA_SUCCESS, "carry digit tensor map rejected for ", bytes,
                    " bytes by ", count, " rows, driver error ", static_cast<int>(result));
  };
  for (unsigned i = 0; i < kWidths && (line << i) <= width; ++i) {
    encode_box(slots[slot(level, i, false)], line << i, 1);
    encode_box(slots[slot(level, i, true)], line << i, height(read));
  }
}

namespace {
using I64 = std::int64_t;

struct Range {
  const char* name;
  std::uintptr_t start, end;

  static Range of(const Tensor& t, const char* name) {
    const auto p = reinterpret_cast<std::uintptr_t>(t.const_data_ptr());
    return {name, p, p + t.numel() * t.element_size()};
  }

  void disjoint(const Range& b) const {
    STD_TORCH_CHECK(end <= b.start || b.end <= start, name, " overlaps ", b.name);
  }
};

Range validate(const Tensor& t, int device, Dtype dtype, Shape expected, const char* name,
               unsigned alignment = alignof(uint4)) {
  check_operand(t, dtype, device, name);
  const auto dims = t.sizes();
  STD_TORCH_CHECK(
      dims.size() == expected.size() && std::equal(dims.begin(), dims.end(), expected.begin()),
      name, " needs ", shape(expected), ", got ", shape(dims));
  const auto range = Range::of(t, name);
  STD_TORCH_CHECK(range.start % alignment == 0, name, " requires ", alignment, "-byte alignment");
  return range;
}
}  // namespace

void run(Tensor num, Tensor den, Tensor workspace, Tensor density, std::vector<Tensor> masks,
         std::vector<I64> slots, std::vector<Tensor> read, std::vector<Tensor> write, Tensor writer,
         Tensor reader, Tensor values, std::optional<Tensor> entry, std::optional<Tensor> exit,
         std::vector<I64> descriptor, bool prepared) {
  check_arch_table();
  STD_TORCH_CHECK(values.is_cuda(), "carry values must be CUDA");
  const auto device = values.get_device_index();
  const DeviceGuard guard(device);
  const auto facts = plan::checked_descriptor<plan::prefill::Kernel>(descriptor, device, "carry");
  const auto call = plan::carry_call(facts);
  const auto arm = plan::carry_arm(facts);
  const int levels = arm.levels;
  STD_TORCH_CHECK(
      levels && levels == call.arm.levels && read.size() == levels && write.size() == levels,
      "carry needs read and write digits for each level and a stored_level permutation");
  STD_TORCH_CHECK(call.tokens > 0 && call.tokens % plan::ProduceLayout::kRowTokens == 0,
                  "carry takes whole 64-token row tiles");
  const auto dims = values.sizes();
  STD_TORCH_CHECK(dims.size() == 4 && dims[0] > 0 && dims[2] > 0 && call.batch_terms > 0
                      && call.batch_terms % dims[0] == 0,
                  "carry values need [batch, tokens, write heads, d_v]");
  const I64 batch = dims[0], heads = dims[2], terms = call.batch_terms / batch;
  STD_TORCH_CHECK(terms % heads == 0 && terms >= heads, "carry needs whole read terms per head");
  const I64 writers = batch * heads, tokens = call.tokens, dv = call.channels;
  STD_TORCH_CHECK(dv > 0 && dv <= 2 * plan::CarryLayout::kWide && dv % 8 == 0,
                  "carry needs an eight-channel multiple, got d_v=", dv);
  STD_TORCH_CHECK(plan::token_rows_fit(call.batch_terms, tokens),
                  "carry digit rows exceed signed coordinates");
  STD_TORCH_CHECK(call.stateful == (entry.has_value() || exit.has_value()),
                  "carry state must match its descriptor");
  const I64 leaves = I64{1} << call.total_bits;
  STD_TORCH_CHECK(call.grid_fits(writers), "carry grid exceeds the launch range");
  const I64 boxes = writers * call.boxes_per_writer();
  std::vector<I64> widths(call.widths, call.widths + levels);
  const auto density_shape = density.sizes();
  STD_TORCH_CHECK(
      density_shape.size() == 4 && density_shape[0] == batch && density_shape[1] == heads,
      "carry density batch and write heads must match values");
  const auto planning =
      carry_plan::prepare(call, device, writers, workspace, density, masks, slots, widths);
  const auto sum = validate(num, device, Dtype::Float, {batch, heads, tokens, dv}, "carry num");
  const auto mass = validate(den, device, Dtype::Float, {batch, heads, tokens}, "carry den");
  const auto scratch = Range::of(workspace, "carry workspace");
  sum.disjoint(mass);
  sum.disjoint(scratch);
  mass.disjoint(scratch);
  const auto check = [&](Range input) {
    sum.disjoint(input);
    mass.disjoint(input);
    scratch.disjoint(input);
  };
  const state_page::Geometry page{static_cast<unsigned>((dv + 31) & ~I64{31})};
  const auto state = [&](const Tensor& t, const char* name) {
    const auto range = validate(t, device, Dtype::Byte,
                                {writers, leaves / state_page::kLeaves, page.atom()}, name);
    check(range);
    return range;
  };
  Range output{};
  if (exit) output = state(*exit, "carry exit state");
  if (entry) {
    const auto input = state(*entry, "carry entry state");
    if (exit && input.start != output.start) output.disjoint(input);
  }
  const auto input = [&](Range in) {
    check(in);
    if (exit) output.disjoint(in);
  };
  input(Range::of(density, "carry density"));
  for (const auto& mask : masks) {
    input(Range::of(mask, "carry mask"));
  }
  input(validate(values, device, Dtype::BFloat16, {batch, tokens, heads, dv}, "carry values"));
  input(validate(writer, device, Dtype::Float, {batch, heads, tokens}, "carry writer product"));
  input(validate(reader, device, Dtype::Float, {batch, terms, tokens}, "carry read product"));
  blackwell::ScheduleInputs args{};
  args.records = planning.records;
  args.box_bits = std::countr_zero(static_cast<std::uint64_t>(call.boxes_per_writer()));
  args.cluster = planning.cluster;
  args.terms = planning.read_terms;
  args.tokens = tokens;
  args.leaf_bits = call.total_bits;
  args.entry = entry ? entry->const_data_ptr<std::uint8_t>() : nullptr;
  args.exit = exit ? exit->mutable_data_ptr<std::uint8_t>() : nullptr;
  args.writers.set_shape(heads, dv);
  args.writers.values = static_cast<const std::uint16_t*>(values.const_data_ptr());
  args.writers.products = writer.const_data_ptr<float>();
  args.reader_products = reader.const_data_ptr<float>();
  args.numerator = num.mutable_data_ptr<float>();
  args.denominator = den.mutable_data_ptr<float>();
  args.byte_unit = blackwell::ScheduleInputs::read_unit(levels);
  unsigned shift = 0;
  for (int i = 0; i < levels; ++i) {
    const int axis = call.order[i];
    args.storage_shift |= shift << (8 * axis);
    shift += plan::carry_shift(call.widths[axis]);
    const auto width = call.widths[i];
    args.widths[i] = width;
    input(validate(read[i], device, Dtype::Byte, {batch, terms, tokens, width}, "carry read",
                   kRoutingAlignment));
    input(validate(write[i], device, Dtype::Byte, {batch, heads, tokens, width}, "carry write",
                   kRoutingAlignment));
    args.readers.encode(i, const_cast<void*>(read[i].const_data_ptr()), width,
                        call.batch_terms * tokens, true);
    args.writers.maps.encode(i, const_cast<void*>(write[i].const_data_ptr()), width,
                             writers * tokens, false);
    for (int j = 0; j <= planning.read_terms; ++j) {
      const auto& mask = planning.masks[j][i];
      args.masks[j][i] = {mask.words, mask.output};
    }
  }
  const auto stream = current_stream(device);
  arm_switch<CarryArmSet>({arm.levels, arm.share, arm.window, arm.stamp}, [&](auto key) {
    using Row = decltype(key);
    if (!prepared) carry_plan::dispatch(call, planning, card_of(device).sms, stream);
    FSLA_CUDA_CHECK(
        (blackwell::launch<Row::values[0], Row::values[1], Row::values[2], Row::values[3]>(
            args, static_cast<unsigned>(boxes), call.slices(), !prepared, stream)));
  });
}

}  // namespace fsla::carry
