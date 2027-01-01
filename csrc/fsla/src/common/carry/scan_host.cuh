// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The plan and numerical replay are ordered on the caller's stream.
#pragma once

#include <cmath>
#include <limits>

#include "carry_backward_plan/host.cuh"
#include "common/carry/scan_inputs.cuh"
#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/carry/cluster_policy.cuh"
#include "common/carry/operands.cuh"
#include "common/select.cuh"
#include "common/state_page.cuh"

namespace fsla::carry::pullback {
using I64 = std::int64_t;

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

template <class Query>
unsigned scan_cluster(const plan::CarryCall& call, unsigned boxes, int sms, unsigned limit,
                      Query query) {
  const auto slices = call.slices();
  return physical_cluster(I64{boxes} * slices, call.boxes_per_writer(), sms, limit,
                          [&](unsigned width) {
                            int resident = 0;
                            FSLA_CUDA_CHECK((query(boxes, slices, width, &resident)));
                            return resident;
                          });
}

template <bool Reverse, class Arguments>
carry_backward_plan::blackwell::Arguments bind_scan(
    Arguments& args, const carry_backward_plan::Binding& binding, int device,
    const std::vector<Tensor>& read, const std::vector<Tensor>& write,
    const std::vector<Tensor>& read_scale, const std::vector<Tensor>& write_scale,
    const std::vector<Tensor>& masks, const std::vector<I64>& slots, const std::vector<I64>& widths,
    const Tensor& density, const Tensor& values, const Tensor& dn, const Tensor& dd,
    std::vector<Tensor>& gradients, Tensor* dv, std::optional<Tensor>& state, Tensor& workspace,
    const Tensor& scratch) {
  const auto& call = binding.call;
  const auto& arm = call.arm;
  const auto levels = widths.size();
  const auto writers = binding.writers, heads = binding.heads;
  const auto batch = writers / heads, terms = call.batch_terms / batch;
  const I64 tokens = call.tokens, channels = call.channels;
  STD_TORCH_CHECK(call.stateful == state.has_value(),
                  "carry scan boundary disagrees with descriptor");
  STD_TORCH_CHECK(read.size() == levels && write.size() == levels && read_scale.size() == levels
                      && write_scale.size() == levels && gradients.size() == levels,
                  "carry scan requires one plane per level");
  validate(scratch, device, Dtype::Byte, {0}, "carry scan scratch", 1);
  auto plan_args = carry_backward_plan::prepare(binding, device, workspace, density, masks, slots);
  const auto& source = plan_args.source;

  Writes writes;
  writes.add(Range::of(workspace, "carry scan plan"));
  if constexpr (Reverse) {
    writes.add(
        validate(*dv, device, Dtype::Float, {batch, tokens, heads, channels}, "value gradient"));
    if (state) {
      const I64 leaves = I64{1} << call.total_bits;
      writes.add(validate(*state, device, Dtype::Float, {batch, heads, leaves, channels + 1},
                          "signed adjoint", alignof(float)));
      args.adjoint = state->mutable_data_ptr<float>();
    }
    args.d_values = dv->mutable_data_ptr<float>();
  } else if (state) {
    const state_page::Geometry page{static_cast<unsigned>((channels + 31) & ~I64{31})};
    const I64 leaves = I64{1} << call.total_bits;
    writes.add(validate(*state, device, Dtype::Byte,
                        {writers, leaves / state_page::kLeaves, page.atom()}, "carry scan state"));
  }
  for (unsigned i = 0; i < levels; ++i)
    writes.add(validate(gradients[i], device, Dtype::Float,
                        {batch, Reverse ? heads : terms, tokens, call.widths[i]},
                        "carry digit gradient"));

  writes.check(Range::of(density, "carry density"));
  for (const auto& mask : masks) writes.check(Range::of(mask, "carry mask"));
  writes.check(
      validate(values, device, Dtype::BFloat16, {batch, tokens, heads, channels}, "carry values"));
  writes.check(
      validate(dn, device, Dtype::Float, {batch, heads, tokens, channels}, "numerator seed"));
  writes.check(validate(dd, device, Dtype::Float, {batch, heads, tokens}, "denominator seed",
                        alignof(float)));

  args.records = plan_args.records;
  args.box_bits = plan::carry_shift(call.boxes_per_writer());
  args.terms = source.read_terms;
  args.tokens = tokens;
  args.logical = binding.logical;
  args.leaf_bits = call.total_bits;
  if constexpr (!Reverse) {
    args.exit = state ? state->mutable_data_ptr<std::uint8_t>() : nullptr;
    args.entry = args.exit;
  }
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
    const auto& deposit = Reverse ? read[i] : write[i];
    const auto& contract = Reverse ? write[i] : read[i];
    args.writers.maps.encode(i, const_cast<void*>(deposit.const_data_ptr()), width,
                             (Reverse ? call.batch_terms : writers) * tokens, false);
    args.readers.encode(i, const_cast<void*>(contract.const_data_ptr()), width,
                        (Reverse ? writers : call.batch_terms) * tokens, true);
    args.gradient[i] = gradients[i].mutable_data_ptr<float>();
    args.write_scale[i] = write_scale[i].const_data_ptr<float>();
    args.read_scale[i] = read_scale[i].const_data_ptr<float>();
    for (unsigned j = 0; j <= args.terms; ++j) {
      const auto& plane = source.masks[j][i];
      args.masks[j][i] = {plane.words, plane.output};
      if ((j == args.terms) == Reverse)
        args.support[Reverse ? 0 : j][i] = plan_args.support[j * plan::kCarryMaxLevels + i];
      else if (plane.words)
        args.deposit_masked = true;
    }
  }

  return plan_args;
}
}  // namespace fsla::carry::pullback
