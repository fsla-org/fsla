// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The plan and numerical replay are ordered on the caller's stream.
#include "carry_backward_read/api.cuh"

#include <cmath>
#include <limits>

#include "carry_backward_plan/host.cuh"
#include "carry_backward_read/blackwell/launch.cuh"
#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/carry/operands.cuh"
#include "common/select.cuh"
#include "common/state_page.cuh"
#include "carry_backward_read_selection.inc"

namespace fsla::carry_backward_read {

FSLA_DEFINE_ARM_SET(CarryBackwardReadArmSet, CARRY_BACKWARD_READ);

std::vector<std::vector<std::int64_t>> arms() { return CarryBackwardReadArmSet::rows(); }

namespace {
using I64 = std::int64_t;
using carry::validate;
using carry::Range;

struct Writes {
  std::vector<Range> ranges;

  void check(Range input) const {
    for (const auto& output : ranges) output.disjoint(input);
  }

  void add(Range output) {
    check(output);
    ranges.push_back(output);
  }
};

template <class Row>
unsigned physical_cluster(unsigned boxes, unsigned slices, int sms, unsigned limit) {
  const I64 blocks = I64{boxes} * slices;
  const auto waves = (blocks + sms - 1) / sms;
  for (unsigned width = limit; width > 1; width /= 2) {
    int resident = 0;
    FSLA_CUDA_CHECK((blackwell::capacity<Row::values[0], Row::values[1], Row::values[2]>(
        boxes, slices, width, &resident)));
    if (resident > 0 && waves * resident * width >= blocks) return width;
  }
  return 1;
}
}  // namespace

std::vector<I64> bytes(I64 device, std::vector<I64> masked, std::vector<I64> widths,
                       std::vector<I64> descriptor, std::optional<I64> allowance) {
  STD_TORCH_CHECK(!allowance || *allowance >= 0, "negative workspace allowance");
  STD_TORCH_CHECK(device >= 0 && device <= std::numeric_limits<int>::max(), "invalid device index");
  const auto binding = carry_backward_plan::binding_of(static_cast<int>(device), widths, "read",
                                                       descriptor, "carry_backward_read");
  binding.size(masked);
  //: No numerical allocation beyond the separately charged planning workspace.
  return {0, 1};
}

void run(std::vector<Tensor> read, std::vector<Tensor> write, std::vector<Tensor> read_scale,
         std::vector<Tensor> write_scale, std::vector<Tensor> masks, std::vector<I64> slots,
         std::vector<I64> widths, Tensor density, Tensor values, Tensor dn, Tensor dd,
         std::vector<Tensor> gradients, std::optional<Tensor> state, Tensor workspace,
         Tensor scratch, std::vector<I64> descriptor) {
  const auto device = check_arch_table(values, "carry_backward_read values");
  const DeviceGuard guard(device);
  const auto binding =
      carry_backward_plan::binding_of(device, widths, "read", descriptor, "carry_backward_read");
  const auto& call = binding.call;
  const auto& arm = call.arm;
  const auto levels = widths.size();
  const auto writers = binding.writers, heads = binding.heads;
  const auto batch = writers / heads, terms = call.batch_terms / batch;
  const I64 tokens = call.tokens, channels = call.channels;
  STD_TORCH_CHECK(call.stateful == state.has_value(),
                  "carry replay boundary disagrees with descriptor");
  STD_TORCH_CHECK(read.size() == levels && write.size() == levels && read_scale.size() == levels
                      && write_scale.size() == levels && gradients.size() == levels,
                  "carry replay requires one plane per level");
  validate(scratch, device, Dtype::Byte, {0}, "carry replay scratch", 1);
  auto plan_args = carry_backward_plan::prepare(binding, device, workspace, density, masks, slots);
  const auto& source = plan_args.source;

  Writes writes;
  writes.add(Range::of(workspace, "carry replay plan"));
  if (state) {
    const state_page::Geometry page{static_cast<unsigned>((channels + 31) & ~I64{31})};
    const I64 leaves = I64{1} << call.total_bits;
    writes.add(validate(*state, device, Dtype::Byte,
                        {writers, leaves / state_page::kLeaves, page.atom()},
                        "carry replay state"));
  }
  for (unsigned i = 0; i < levels; ++i)
    writes.add(validate(gradients[i], device, Dtype::Float, {batch, terms, tokens, call.widths[i]},
                        "carry read gradient"));

  writes.check(Range::of(density, "carry density"));
  for (const auto& mask : masks) writes.check(Range::of(mask, "carry mask"));
  writes.check(
      validate(values, device, Dtype::BFloat16, {batch, tokens, heads, channels}, "carry values"));
  writes.check(
      validate(dn, device, Dtype::Float, {batch, heads, tokens, channels}, "numerator seed"));
  writes.check(validate(dd, device, Dtype::Float, {batch, heads, tokens}, "denominator seed",
                        alignof(float)));

  blackwell::Inputs args{};
  args.records = plan_args.records;
  args.box_bits = plan::carry_shift(call.boxes_per_writer());
  args.terms = source.read_terms;
  args.tokens = tokens;
  args.logical = binding.logical;
  args.leaf_bits = call.total_bits;
  args.exit = state ? state->mutable_data_ptr<std::uint8_t>() : nullptr;
  args.entry = args.exit;
  args.writers.set_shape(heads, channels);
  args.writers.values = static_cast<const std::uint16_t*>(values.const_data_ptr());
  args.dn = dn.const_data_ptr<float>();
  args.dd = dd.const_data_ptr<float>();
  args.unit = static_cast<float>(std::pow(255.0, -arm.levels));
  unsigned shift = 0;
  for (unsigned i = 0; i < levels; ++i) {
    const auto axis = call.order[i];
    args.storage_shift |= shift << (8 * axis);
    shift += plan::carry_shift(call.widths[axis]);
    const auto width = call.widths[i];
    args.widths[i] = width;
    args.digits[i] = widths[i];
    writes.check(validate(read[i], device, Dtype::Byte, {batch, terms, tokens, width},
                          "carry read digits", kRoutingAlignment));
    writes.check(validate(write[i], device, Dtype::Byte, {batch, heads, tokens, width},
                          "carry write digits", kRoutingAlignment));
    writes.check(validate(read_scale[i], device, Dtype::Float, {batch, terms, tokens}, "read scale",
                          alignof(float)));
    writes.check(validate(write_scale[i], device, Dtype::Float, {batch, heads, tokens},
                          "write scale", alignof(float)));
    args.readers.encode(i, const_cast<void*>(read[i].const_data_ptr()), width,
                        call.batch_terms * tokens, true);
    args.writers.maps.encode(i, const_cast<void*>(write[i].const_data_ptr()), width,
                             writers * tokens, false);
    args.gradient[i] = gradients[i].mutable_data_ptr<float>();
    args.write_scale[i] = write_scale[i].const_data_ptr<float>();
    args.read_scale[i] = read_scale[i].const_data_ptr<float>();
    for (unsigned j = 0; j <= args.terms; ++j) {
      const auto& plane = source.masks[j][i];
      args.masks[j][i] = {plane.words, plane.output};
      if (j < args.terms) args.support[j][i] = plan_args.support[j * plan::kCarryMaxLevels + i];
    }
  }

  const auto stream = current_stream(device);
  const auto sms = card_of(device).sms;
  const auto boxes = static_cast<unsigned>(writers * call.boxes_per_writer());
  arm_switch<CarryBackwardReadArmSet>({arm.levels, arm.share, arm.window}, [&](auto key) {
    using Row = decltype(key);
    args.cluster = physical_cluster<Row>(boxes, call.slices(), sms, source.cluster);
    plan_args.capacity = args.cluster;
    carry_backward_plan::dispatch(call, plan_args, sms, stream);
    FSLA_CUDA_CHECK((blackwell::launch<Row::values[0], Row::values[1], Row::values[2]>(
        args, boxes, call.slices(), stream)));
  });
}

}  // namespace fsla::carry_backward_read
