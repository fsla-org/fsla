// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Planning and both scans use the forward carry window and channel slices.
#pragma once

#include <array>
#include "plan/prefill_arms.h"
#include "plan/prefill_backward/facts.h"

namespace fsla::plan {

using BackwardCarryArm = std::array<int, 3>;
using BackwardCarryReach = Reach<BackwardCarryArm, CarryLayout::kMaxLevels * 2>;

constexpr BackwardCarryReach backward_carry_reach(const prefill_backward::Facts& facts) {
  using R = prefill_backward::Reader;
  BackwardCarryReach out;
  const auto window = carry_window<R, CarryBlock::Teams>(facts);
  if (!window || in(R::levels(facts), 1, kCarryMaxLevels) != Truth::kYes
      || in(R::d_v(facts), 1, 2 * CarryLayout::kWide) != Truth::kYes)
    out.hole();
  for (int depth = 1; depth <= kCarryMaxLevels; ++depth) {
    if (eq(R::levels(facts), depth) == Truth::kNo) continue;
    fork(
        ge(R::d_v(facts), CarryLayout::kWide),
        [&] { out.arm({depth, CarryLayout::kWide, window}); },
        [&] { out.arm({depth, CarryBlock::kQuarter, window}); });
  }
  return out;
}

struct BackwardCarryCall {
  CarryCall geometry;
  std::int64_t logical, terms, heads;
};

constexpr BackwardCarryCall backward_carry_call(const prefill_backward::Facts& facts) {
  using R = prefill_backward::Reader;
  const auto key = backward_carry_reach(facts).one();
  return {carry_geometry<R>(facts, {key[0], key[1], key[2], 0}), R::logical_tokens(facts).lo,
          R::read_terms(facts).lo, R::write_heads(facts).lo};
}

}  // namespace fsla::plan
