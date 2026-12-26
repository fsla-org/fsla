// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The planning launch and carry agree on the resource envelope before either sees the masks
// (docs/specs/kernels/carry_plan/blackwell.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <tuple>

#include "plan/carry_layout.h"
#include "plan/intra_layout.h"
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
using CarryReach = Reach<CarryArm, CarryLayout::kMaxLevels * CarryPair::kShares * kStampLevels>;

//: A window is four pages of one token mask word per lane. It is common to all arms of one prefill.
constexpr int prefill_window(const prefill::Facts& d) {
  using R = prefill::Reader;
  using L = CarryLayout;
  constexpr int window = 4 * L::kPage;
  const auto fits = all(ge(R::smem_per_cta_optin(d), CarryPair::kRequiredBytes),
                        ge(R::max_threads_per_sm(d), CarryPair::kWarps * 32),
                        ge(R::regs_per_sm(d), CarryPair::kWarps * 32 * CarryPair::kRegisters));
  return fits == Truth::kYes ? window : 0;
}

constexpr CarryReach carry_reach(const prefill::Facts& d) {
  using R = prefill::Reader;
  using L = CarryLayout;
  CarryReach out;
  const auto hole = [&] { out.hole(); };
  const auto axis = [&](Interval values, int lo, int hi, auto visit) {
    if (in(values, lo, hi) != Truth::kYes) hole();
    for (int v = lo; v <= hi; ++v) {
      if (eq(values, v) != Truth::kNo) visit(v);
    }
  };
  axis(R::levels(d), 1, L::kMaxLevels, [&](int levels) {
    ladder(R::d_v(d), 1, CarryPair::kBounds, CarryPair::kShares, hole, [&](std::size_t index) {
      const int share = CarryPair::kBounds[index] / CarryPair::kMembers;
      const int window = prefill_window(d);
      if (!window) return hole();
      axis(R::stamp(d), 0, kStampLevels - 1,
           [&](int stamp) { out.arm({levels, share, window, stamp}); });
    });
  });
  return out;
}

constexpr CarryArm carry_arm(const prefill::Facts& d) { return carry_reach(d).one(); }

struct CarryCall {
  CarryArm arm;
  int channels, tokens, batch_terms, total_bits;
  bool stateful;
  int widths[CarryLayout::kMaxLevels], order[CarryLayout::kMaxLevels];

  constexpr int volume() const { return 1 << CarryPair{arm.share}.volume_bits(total_bits); }

  //: A single coefficient stream covers both CTAs, including both passes of a wide value.
  constexpr int slices() const { return 1; }

  constexpr std::int64_t blocks_per_writer() const {
    return (std::int64_t{1} << total_bits) / volume() * CarryPair::kMembers;
  }

  //: The CTAs launched as one cluster, as a power of two: the card's largest, within the CTAs
  //: one head has. One low bit always belongs to the channel partner.
  constexpr int cluster_bits() const {
    const int boxes = 1 + total_bits - CarryPair{arm.share}.volume_bits(total_bits);
    return boxes < CarryLayout::kClusterBits ? boxes : CarryLayout::kClusterBits;
  }
};

//: A point descriptor has one stored permutation, reversed here for innermost-first traversal.
constexpr CarryCall carry_call(const prefill::Facts& d) {
  using R = prefill::Reader;
  const auto arm = carry_arm(d);
  const Interval widths[] = {R::width_bits_1(d), R::width_bits_2(d), R::width_bits_3(d),
                             R::width_bits_4(d)};
  const Interval order[] = {R::stored_level_1(d), R::stored_level_2(d), R::stored_level_3(d),
                            R::stored_level_4(d)};
  CarryCall call{arm,
                 static_cast<int>(R::d_v(d).lo),
                 static_cast<int>(R::tokens(d).lo),
                 static_cast<int>(R::batch_terms(d).lo),
                 0,
                 R::stateful(d).lo != 0,
                 {},
                 {}};
  int used = 0;
  for (int i = 0; i < arm.levels; ++i) {
    const int level = static_cast<int>(order[i].lo) - 1;
    if (level < 0 || level >= arm.levels || (used & (1 << level))) return {};
    used |= 1 << level;
    call.order[arm.levels - 1 - i] = level;
    call.widths[i] = 1 << widths[i].lo;
    call.total_bits += static_cast<int>(widths[i].lo);
  }
  return call;
}

//: THE INTRA'S ARM (docs/specs/kernels/intra/blackwell.md): the stored value width, a value's 32-channel groups, the
//: depth, the digits of the widest level, the prefill's window and the stamp level
struct IntraArm {
  int channels, depth, widest, window, stamp;

  constexpr bool operator==(const IntraArm&) const = default;

  constexpr bool operator<(const IntraArm& b) const {
    return std::tie(channels, depth, widest, window, stamp)
           < std::tie(b.channels, b.depth, b.widest, b.window, b.stamp);
  }
};

inline constexpr int kIntraWidths[] = {32, 64, 96, 128};
//: FIXED by the schema's widths: the widest level's bits, 16 to 256 digits
inline constexpr int kIntraWidestBits[] = {4, 5, 6, 7, 8};
using IntraReach = Reach<IntraArm, 20>;

//: The intra carries no stamps: a stamped call runs its unstamped arm.
constexpr IntraReach intra_reach(const prefill::Facts& d) {
  using R = prefill::Reader;
  IntraReach out;
  const auto hole = [&] { out.hole(); };
  const Interval bits[] = {R::width_bits_1(d), R::width_bits_2(d), R::width_bits_3(d),
                           R::width_bits_4(d)};
  int depth = 0;
  Interval widest{0, 0};
  for (const auto& level : bits) {
    if (!level.hi) continue;
    if (!level.lo) return hole(), out;
    ++depth;
    widest = {level.lo > widest.lo ? level.lo : widest.lo,
              level.hi > widest.hi ? level.hi : widest.hi};
  }
  ladder(R::d_v(d), 1, kIntraWidths, 4, hole, [&](std::size_t index) {
    const int window = prefill_window(d);
    if (!window || !depth) return hole();
    fork(
        in(R::stamp(d), 0, kStampLevels - 1),
        [&] {
          ladder(widest, 4, kIntraWidestBits, 5, hole, [&](std::size_t rung) {
            out.arm({kIntraWidths[index], depth, 1 << kIntraWidestBits[rung], window, 0});
          });
        },
        hole);
  });
  return out;
}

constexpr IntraArm intra_arm(const prefill::Facts& d) { return intra_reach(d).one(); }

//: A point descriptor's intra call: its arm, the caller's value width, its tokens, its read term planes and
//: its levels' aligned widths in the bundle's order.
struct IntraCall {
  IntraArm arm;
  int channels, tokens, batch_terms, levels;
  int widths[IntraLayout::kMaxLevels];
};

constexpr IntraCall intra_call(const prefill::Facts& d) {
  using R = prefill::Reader;
  const Interval bits[] = {R::width_bits_1(d), R::width_bits_2(d), R::width_bits_3(d),
                           R::width_bits_4(d)};
  IntraCall call{intra_arm(d),
                 static_cast<int>(R::d_v(d).lo),
                 static_cast<int>(R::tokens(d).lo),
                 static_cast<int>(R::batch_terms(d).lo),
                 0,
                 {}};
  for (const auto& level : bits)
    if (level.lo) call.widths[call.levels++] = 1 << level.lo;
  return call;
}

//: Every descriptor reaches the same unstamped readout, including a stamped prefill.
struct ReadoutArm {
  int stamp;

  constexpr bool operator==(const ReadoutArm&) const = default;

  constexpr bool operator<(const ReadoutArm& b) const { return stamp < b.stamp; }
};

using ReadoutReach = Reach<ReadoutArm, 1>;

constexpr ReadoutReach readout_reach(const prefill::Facts& d) {
  ReadoutReach out;
  fork(
      in(prefill::Reader::stamp(d), 0, kStampLevels - 1), [&] { out.arm({0}); },
      [&] { out.hole(); });
  return out;
}

constexpr ReadoutArm readout_arm(const prefill::Facts& d) { return readout_reach(d).one(); }

struct ReadoutCall {
  ReadoutArm arm;
  std::int64_t tokens, channels, batch_terms, sms;
};

constexpr ReadoutCall readout_call(const prefill::Facts& d) {
  using R = prefill::Reader;
  return {readout_arm(d), R::tokens(d).lo, R::d_v(d).lo, R::batch_terms(d).lo, R::sm_count(d).lo};
}

}  // namespace fsla::plan
