// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <bit>

#include "common/produce/routing.cuh"
#include "produce_prefill_backward/blackwell/launch.cuh"

namespace fsla::produce_prefill_backward::blackwell {

struct Plane {
  const std::uint8_t* hi;
  const std::int8_t* lo;
  const float* scale;
  const float* gradient;
};

//: Group the already validated rows by physical width. Their projection offsets,
//: maximum slots and masks all follow the original solve order.
struct Program {
  using Layout = plan::ProduceLayout;
  static constexpr int kClasses =
      std::bit_width(static_cast<unsigned>(Layout::kTileColumns / Layout::kBlockDigits));

  Activation groups[kClasses]{};
  unsigned counts[kClasses]{};

  void add(const produce::RowTarget& row, unsigned width, unsigned column, const Plane& write,
           const Plane& read, const std::uint32_t* support, const float* maxima,
           unsigned maximum_count, int maximum_slot, const std::int8_t* slots, unsigned tokens,
           unsigned terms, bool last, bool gain_only) {
    unsigned uses = (row.tied << 1) | (1u << row.side);
    if (gain_only) {
      if (row.level) return;
      for (unsigned side = 0; side <= terms; ++side)
        if (slots[side] < 0) uses &= ~(1u << side);
      if (!uses) return;
    }
    const unsigned lines = (width + Layout::kBlockDigits - 1) / Layout::kBlockDigits;
    const unsigned index = std::bit_width(lines - 1);
    auto& job = groups[index].solves[counts[index]++];
    const auto& source = row.side ? read : write;
    job.hi = source.hi;
    job.lo = source.lo;
    job.support = support;
    job.d_read = read.gradient;
    //: The owner supplies p. The first requested cotangent can instead
    //: be a tied read when only gain biases are requested.
    const unsigned first = std::countr_zero(uses);
    job.first_side = first;
    job.first_stride = first ? terms : 1;
    job.first_slot = row.level ? -1 : slots[first];
    const unsigned aligned = Layout::kBlockDigits << index;
    job.first_gradient =
        first ? read.gradient + std::int64_t{first - 1} * tokens * aligned : write.gradient;
    job.column = column;
    job.width = width;
    job.uses = uses;
    job.owner = row.side;
    job.code = row.code;
    job.first_level = row.level == 0;
    job.clears_tail = last;
    if (job.first_level && maximum_slot >= 0) {
      job.maximum = maxima + std::int64_t{maximum_slot} * tokens;
      job.maximum_stride = maximum_count;
    } else {
      unsigned plain = row.side;
      if (job.first_level && slots[plain] >= 0) {
        //: The absence of a saved maximum guarantees an ungained tied reader.
        unsigned tied = row.tied;
        while (slots[plain] >= 0) {
          plain = 1 + std::countr_zero(tied);
          tied &= tied - 1;
        }
      }
      job.maximum = plain ? read.scale + std::int64_t{plain - 1} * tokens : write.scale;
      job.maximum_stride = plain ? terms : 1;
    }
  }

  //: Workspace holds all Z rows followed by the current panel's FP32 bias partials.
  //: Bias and both projections finish on the caller stream before its next use.
  template <class Run, class Reduce>
  void panel(const PanelLayout& layout, PanelLayout::Range span, PanelLayout::Index capacity,
             unsigned heads, unsigned tokens, unsigned logical, unsigned terms, unsigned routed,
             unsigned gain_count, const std::int8_t* slots, const float* gains,
             std::uint8_t* scratch, float* d_route_bias, float* d_gain_bias, Run run,
             Reduce reduce) {
    auto* partials = layout.bias_columns
                         ? reinterpret_cast<float*>(scratch + layout.z_bytes(capacity))
                         : nullptr;
    for (int index = 0; index < kClasses; ++index) {
      if (!counts[index]) continue;
      auto& a = groups[index];
      for (unsigned s = 0; s <= terms; ++s) a.slots[s] = slots[s];
      a.gains = gains;
      a.z = layout.pitch ? reinterpret_cast<std::uint16_t*>(scratch) : nullptr;
      a.partials = partials;
      a.jobs = RowDivisor::of(counts[index]);
      a.sequence_tiles = RowDivisor::of(tokens / Layout::kRowTokens);
      a.first_tile = static_cast<unsigned>(span.first);
      a.count = static_cast<unsigned>(span.count);
      a.tokens = tokens;
      a.logical = logical;
      a.heads = heads;
      a.terms = terms;
      a.routed = routed;
      a.gain_count = gain_count;
      a.route_bias = d_route_bias ? routed : 0;
      a.gain_bias = d_gain_bias ? gain_count : 0;
      a.pitch = layout.pitch;
      run(Layout::kBlockDigits << index, a);
    }
    if (partials) {
      const unsigned route_width = d_route_bias ? routed : 0;
      const unsigned stride = route_width + (d_gain_bias ? gain_count : 0);
      reduce(Bias{partials, d_route_bias, d_gain_bias, RowDivisor::of(stride), route_width,
                  static_cast<unsigned>(span.count), layout.bias_columns});
    }
  }
};

}  // namespace fsla::produce_prefill_backward::blackwell
