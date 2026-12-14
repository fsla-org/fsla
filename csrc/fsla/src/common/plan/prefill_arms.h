// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The planning launch and carry agree on the resource envelope before either sees the masks
// (docs/specs/kernels/carry_plan/blackwell.md).
#pragma once

#include <cstddef>
#include <tuple>

#include "plan/carry_layout.h"
#include "plan/prefill/facts.h"
#include "plan/rules.h"

namespace fsla::plan {

struct CarryArm {
  int levels, share, window, stamp;

  constexpr bool operator==(const CarryArm&) const = default;

  constexpr bool operator<(const CarryArm& b) const {
    return std::tie(levels, share, window, stamp) < std::tie(b.levels, b.share, b.window, b.stamp);
  }
};

//: FIXED by the stamp contract, unstamped, coarse and detailed
inline constexpr int kStampLevels = 3;
using CarryReach = Reach<CarryArm, CarryLayout::kMaxLevels * 2 * kStampLevels>;

//: A window spans one token mask word per lane. It is common to all arms of one prefill.
constexpr int prefill_window(const prefill::Facts& d) {
  using R = prefill::Reader;
  using L = CarryLayout;
  constexpr L full{L::kMaxLevels, L::kNarrow};
  constexpr L wide{L::kMaxLevels, L::kWide};
  const auto fits =
      all(ge(R::smem_per_cta_optin(d), full.minimum_bytes()),
          ge(R::smem_per_cta_optin(d), wide.minimum_bytes()), ge(R::max_threads_per_sm(d), 16 * 32),
          ge(R::regs_per_sm(d), 16 * 32 * 128));
  return fits == Truth::kYes ? 32 * 32 : 0;
}

constexpr CarryReach carry_reach(const prefill::Facts& d) {
  using R = prefill::Reader;
  using L = CarryLayout;
  CarryReach out;
  const auto hole = [&] { out.hole(); };
  constexpr int widths[] = {L::kNarrow, 2 * L::kWide};
  const auto axis = [&](Interval values, int lo, int hi, auto visit) {
    if (in(values, lo, hi) != Truth::kYes) hole();
    for (int v = lo; v <= hi; ++v) {
      if (eq(values, v) != Truth::kNo) visit(v);
    }
  };
  axis(R::levels(d), 1, L::kMaxLevels, [&](int levels) {
    ladder(R::d_v(d), 1, widths, 2, hole, [&](std::size_t index) {
      const int share = index == 0 ? L::kNarrow : L::kWide;
      const int window = prefill_window(d);
      if (!window) return hole();
      axis(R::stamp(d), 0, kStampLevels - 1,
           [&](int stamp) { out.arm({levels, share, window, stamp}); });
    });
  });
  return out;
}

constexpr CarryArm carry_arm(const prefill::Facts& d) { return carry_reach(d).one(); }

}  // namespace fsla::plan
