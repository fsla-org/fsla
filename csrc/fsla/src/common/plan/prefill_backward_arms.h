// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>

#include "plan/prefill_backward/facts.h"
#include "plan/rules.h"

namespace fsla::plan {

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
