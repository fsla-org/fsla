// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <bit>
#include <limits>
#include <optional>

#include "produce_prefill_backward/panel.h"

namespace fsla::produce_prefill_backward {

// The binder holds all regions for one panel. Device work from the next
// panel cannot start using them until both projections and finishes retire.
struct WorkspacePlan {
  using Index = PanelLayout::Index;
  using Range = PanelLayout::Range;
  using Schedule = PanelLayout::Schedule;

  struct Geometry {
    PanelLayout layout;
    Index hidden, route_rows, value_rows, sms, edges;
  };

  struct Region {
    Index offset, bytes;
  };

  Schedule schedule;
  Region value, bias, route_partials, value_partials;
  Index route_slices, value_slices, payload, alignment;

  static constexpr Index kValueWeights = 16;
  static constexpr Index kBiasSlices = 4;
  static constexpr Index kMaxWeightSlices = 8;
  static constexpr Index kProjectionWidth = 128;

  static constexpr Index ceil(Index n, Index d) { return n ? 1 + (n - 1) / d : 0; }

  static constexpr std::optional<WorkspacePlan> select(Geometry g, std::optional<Index> allowance) {
    constexpr auto kMax = std::numeric_limits<Index>::max();
    if (g.layout.tiles < 1 || g.layout.pitch < 0 || g.layout.pitch > kMax / (2 * PanelLayout::kRows)
        || g.layout.bias_columns < 0 || g.layout.bias_columns > kMax / (4 * kBiasSlices)
        || g.hidden < 1 || g.route_rows < 1 || g.value_rows < 1 || g.sms < 1 || g.sms > kMax / 2
        || g.route_rows > kMax / 4 / g.hidden || g.value_rows > kMax / 4 / g.hidden
        || (allowance && *allowance < 0))
      return std::nullopt;

    const Index z_unit = g.layout.z_bytes(1);
    if (z_unit > kMax - 4 * g.layout.bias_columns) return std::nullopt;
    const Index unit = z_unit + 4 * g.layout.bias_columns;
    const auto value_pitch = ceil(g.value_rows, PanelLayout::kStep) * PanelLayout::kStep;
    if (value_pitch > kMax / (2 * PanelLayout::kRows)
        || unit > kMax - 2 * PanelLayout::kRows * value_pitch)
      return std::nullopt;
    const Index value_unit = 2 * PanelLayout::kRows * value_pitch;
    const Index route_plane = 4 * g.route_rows * g.hidden;
    const Index value_plane = 4 * g.value_rows * g.hidden;

    const Index col_tiles = ceil(g.hidden, kProjectionWidth);
    const auto slices = [&](Index work, Index launches, Index tiles, Index funded) {
      if (!work) return Index{1};
      const auto want = std::max<Index>(1, launches / work);
      const auto count = std::min({want, tiles, funded, kMaxWeightSlices});
      return static_cast<Index>(std::bit_floor(static_cast<std::uint64_t>(count)));
    };
    const Index route_tiles = ceil(g.route_rows, kProjectionWidth) * col_tiles;
    const Index value_tiles = ceil(g.value_rows, kProjectionWidth) * col_tiles;

    auto mode = [&](bool shared_values) -> std::optional<WorkspacePlan> {
      constexpr Index kLine = plan::ProduceLayout::kLineBytes;
      const Index alignment = shared_values ? kLine : g.layout.alignment();
      const Index overhead = alignment - 1;
      const Index panel_unit = unit + (shared_values ? value_unit : 0);
      if (allowance && *allowance < overhead) return std::nullopt;
      const Index cap = allowance ? *allowance - (alignment - 1) : panel_unit;
      if (cap < panel_unit) return std::nullopt;
      // The exact packing cost is monotone in capacity. Recovering with
      // only the spent bytes therefore selects the same balanced panel.
      const auto fits = [&](Index rows) {
        const Index bytes = rows * panel_unit;
        const Index pad = shared_values ? (kLine - rows * unit % kLine) % kLine : 0;
        return pad <= cap - bytes;
      };
      Index limit = panel_unit ? cap / panel_unit : g.layout.tiles;
      if (!fits(limit)) --limit;
      if (!limit) return std::nullopt;
      const Schedule ranges{g.layout.tiles, ceil(g.layout.tiles, limit)};
      const Index rows = ranges.capacity();
      Index used = rows * unit;
      const auto reserve = [&](Index size) {
        const Region result{used, size};
        used += size;
        return result;
      };
      if (shared_values) used += (kLine - used % kLine) % kLine;
      const auto value = reserve(shared_values ? rows * value_unit : 0);
      if (!used && (g.edges & kValueWeights)) {
        const Index slack = alignof(float) - 1;
        if (cap < value_plane || cap - value_plane < slack)
          return WorkspacePlan{ranges, value, {}, {}, {}, 1, 1, 0, 1};
        const Index funded = 1 + (cap - slack) / value_plane;
        const auto chosen = slices(value_tiles, g.sms, rows, funded);
        const auto partials = reserve((chosen - 1) * value_plane);
        return WorkspacePlan{ranges, value,    {},
                             {},     partials, 1,
                             chosen, used,     used ? static_cast<Index>(alignof(float)) : 1};
      }
      const Index bias_bytes = g.layout.bias_columns * kBiasSlices * 4;
      const auto bias = reserve(rows >= kBiasSlices && cap - used >= bias_bytes ? bias_bytes : 0);
      const Index r = g.edges & PanelLayout::kRouteWeights
                          ? slices(route_tiles, 2 * g.sms, rows, 1 + (cap - used) / route_plane)
                          : 1;
      const auto route_partials = reserve((r - 1) * route_plane);
      const Index v = g.edges & kValueWeights
                          ? slices(value_tiles, g.sms, rows, 1 + (cap - used) / value_plane)
                          : 1;
      const auto value_partials = reserve((v - 1) * value_plane);
      return WorkspacePlan{ranges, value, bias, route_partials, value_partials,
                           r,      v,     used, alignment};
    };

    const auto direct = mode(false);
    //: Share dV when both contractions consume it and the copy is reused
    //: across more than two hidden column tiles.
    if (allowance && (g.edges & PanelLayout::kHidden) && (g.edges & kValueWeights)
        && col_tiles > 2) {
      const auto shared = mode(true);
      if (shared && shared->schedule.panels <= 2) return shared;
    }
    return direct;
  }

  static constexpr std::optional<WorkspacePlan> recover(Geometry g, Index payload,
                                                        Index alignment) {
    if (payload < 0 || alignment < 1 || payload > INT64_MAX - (alignment - 1)) return std::nullopt;
    const auto plan = select(g, payload + alignment - 1);
    return plan && plan->payload == payload && plan->alignment == alignment ? plan : std::nullopt;
  }
};

}  // namespace fsla::produce_prefill_backward
