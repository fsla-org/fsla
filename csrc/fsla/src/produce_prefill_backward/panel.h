// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <optional>

#include "plan/produce_layout.h"

namespace fsla::produce_prefill_backward {

//: Inputs are the validated physical segment extents and packed columns of one writer.
//: A tile never crosses a batch boundary. Only the complete writer block has a K tail.
struct PanelLayout {
  using Index = std::int64_t;
  static constexpr Index kRows = plan::ProduceLayout::kRowTokens;
  static constexpr Index kStep = plan::ProduceLayout::kStepK;
  static constexpr Index kWeightFinishThreads = 128;
  static constexpr Index kHidden = 1, kRouteWeights = 2, kRouteBias = 4, kGainBias = 8;

  Index tiles, pitch, bias_columns;

  static constexpr PanelLayout of(Index batch, Index tokens, Index heads, Index routed, Index gains,
                                  Index edges) {
    const Index columns = heads * (routed + gains);
    const Index publish = edges & (kHidden | kRouteWeights);
    const Index bias = (edges & kRouteBias ? routed : 0) + (edges & kGainBias ? gains : 0);
    return {batch * (tokens / kRows), publish ? (columns + kStep - 1) / kStep * kStep : 0,
            heads * bias};
  }

  constexpr Index alignment() const {
    return pitch ? plan::ProduceLayout::kLineBytes : (bias_columns ? alignof(float) : 1);
  }

  constexpr Index z_bytes(Index capacity) const {
    return capacity * kRows * pitch * sizeof(std::uint16_t);
  }

  constexpr Index tile_bytes() const { return z_bytes(1) + bias_columns * sizeof(float); }

  struct Range {
    Index first, count;
  };

  struct Schedule {
    Index tiles, panels;

    constexpr Range range(Index i) const {
      const Index base = tiles / panels, extra = tiles % panels;
      return {i * base + (i < extra ? i : extra), base + (i < extra)};
    }

    constexpr Index capacity() const { return range(0).count; }
  };

  //: Use the fewest launches that fit, then remove unused capacity by balancing the tail.
  constexpr std::optional<Schedule> select(std::optional<Index> allowance) const {
    const Index unit = tile_bytes();
    if (allowance && *allowance < 0) return std::nullopt;
    if (!unit) return Schedule{tiles, 1};
    const Index overhead = alignment() - 1;
    if (allowance && *allowance < unit + overhead) return std::nullopt;
    const Index limit = allowance ? (*allowance - overhead) / unit : 1;
    return Schedule{tiles, 1 + (tiles - 1) / limit};
  }

  //: The launch receives just the payload view. Accept exactly the canonical selections.
  constexpr std::optional<Schedule> recover(Index payload) const {
    if (payload < 0 || payload > INT64_MAX - (alignment() - 1)) return std::nullopt;
    const auto plan = select(payload + (alignment() - 1));
    if (!plan || plan->capacity() * tile_bytes() != payload) return std::nullopt;
    return plan;
  }
};

}  // namespace fsla::produce_prefill_backward
