// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>

#include "plan/intra_backward_layout.h"
#include "plan/prefill_arms.h"
#include "plan/prefill_backward/facts.h"
#include "plan/rules.h"

namespace fsla::plan {

using PullbackArm = std::array<int, 3>;
using PullbackReach = Reach<PullbackArm, 20>;

constexpr std::array<Interval, IntraLayout::kMaxLevels> pullback_levels(
    const prefill_backward::Facts& d) {
  using R = prefill_backward::Reader;
  return {R::width_bits_1(d), R::width_bits_2(d), R::width_bits_3(d), R::width_bits_4(d)};
}

constexpr PullbackReach pullback_reach(const prefill_backward::Facts& d) {
  using R = prefill_backward::Reader;
  PullbackReach out;
  Interval widest{};
  int depth = 0;
  const auto hole = [&] { out.hole(); };
  for (const auto level : pullback_levels(d)) {
    if (!level.hi) continue;
    if (!level.lo) return hole(), out;
    widest = {std::max(widest.lo, level.lo), std::max(widest.hi, level.hi)};
    ++depth;
  }
  if (!depth || R::levels(d).lo != depth || R::levels(d).hi != depth) return hole(), out;
  ladder(R::d_v(d), 8, kIntraWidths, 4, hole, [&](std::size_t c) {
    ladder(widest, 4, kIntraWidestBits, 5, hole,
           [&](std::size_t w) { out.arm({depth, 1 << kIntraWidestBits[w], kIntraWidths[c]}); });
  });
  return out;
}

struct PullbackCall {
  PullbackArm arm;
  intra_backward::Shape shape;
  int tokens, logical, heads, count;
};

constexpr PullbackCall pullback_call(const prefill_backward::Facts& d) {
  using R = prefill_backward::Reader;
  const auto arm = pullback_reach(d).one();
  intra_backward::Shape shape{
      {}, arm[0], static_cast<int>(R::read_terms(d).lo), static_cast<int>(R::d_v(d).lo)};
  const auto bits = pullback_levels(d);
  for (int i = 0; i < shape.levels; ++i) shape.widths[i] = 1 << bits[i].lo;
  return {arm,
          shape,
          static_cast<int>(R::tokens(d).lo),
          static_cast<int>(R::logical_tokens(d).lo),
          static_cast<int>(R::write_heads(d).lo),
          static_cast<int>(R::batch_terms(d).lo)};
}

using SeedArm = std::array<int, 1>;
using SeedReach = Reach<SeedArm, 5>;

constexpr SeedReach seed_reach(const prefill_backward::Facts& facts) {
  //: Four FP32 channels per lane. The shuffle tree needs a power of two lanes.
  constexpr int widths[] = {8, 16, 32, 64, 128};
  SeedReach out;
  ladder(
      prefill_backward::Reader::d_v(facts), 8, widths, 5, [&] { out.hole(); },
      [&](std::size_t i) { out.arm({widths[i] / 4}); });
  return out;
}

struct SeedCall {
  SeedArm arm;
  std::int64_t tokens, logical, heads, terms, count, channels;
};

constexpr SeedCall seed_call(const prefill_backward::Facts& facts) {
  using R = prefill_backward::Reader;
  return {seed_reach(facts).one(),  R::tokens(facts).lo,     R::logical_tokens(facts).lo,
          R::write_heads(facts).lo, R::read_terms(facts).lo, R::batch_terms(facts).lo,
          R::d_v(facts).lo};
}

}  // namespace fsla::plan
