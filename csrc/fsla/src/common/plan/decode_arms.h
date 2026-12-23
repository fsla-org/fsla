// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE DECODE STEP'S MATCHER (docs/specs/kernels/decode/blackwell.md#arms): its arm the stored value width, depth and stamp level;
// the level widths, the state's level order, the read terms, the value width and the write heads are run time.
#pragma once

#include <cstddef>
#include <cstdint>
#include <tuple>

#include "plan/decode/facts.h"
#include "plan/rules.h"

namespace fsla::plan {

//: the key of `decode_kernel<Build, channels, depth, stamp>`
struct DecodeArm {
  int channels, depth, stamp;

  constexpr bool operator==(const DecodeArm&) const = default;

  constexpr bool operator<(const DecodeArm& o) const {
    return std::tie(channels, depth, stamp) < std::tie(o.channels, o.depth, o.stamp);
  }
};

struct DecodeLayout {
  //: FIXED by the schema's levels and by a page's sixteen leaves.
  static constexpr int kMaxLevels = 4, kAtomBits = 4;
  //: FIXED by the contract: a level's widest log2 and the most read terms a head.
  static constexpr int kMostBits = 8, kMostTerms = 16;
};

inline constexpr int kDecodeWidths[] = {32, 64, 96, 128};
inline constexpr int kDecodeWidthCount = sizeof(kDecodeWidths) / sizeof(kDecodeWidths[0]);
//: FIXED by the decode descriptors. Plain arms use level zero and measurement arms use level one.
inline constexpr int kDecodeStampLevels = 2;
using DecodeReach =
    Reach<DecodeArm, kDecodeWidthCount * DecodeLayout::kMaxLevels * kDecodeStampLevels>;

constexpr DecodeReach decode_reach(const decode::Facts& d) {
  using R = decode::Reader;
  DecodeReach out;
  const auto hole = [&] { out.hole(); };
  if (in(R::levels(d), 1, DecodeLayout::kMaxLevels) != Truth::kYes) hole();
  if (in(R::stamp(d), 0, kDecodeStampLevels - 1) != Truth::kYes) hole();
  for (int depth = 1; depth <= DecodeLayout::kMaxLevels; ++depth) {
    if (eq(R::levels(d), depth) == Truth::kNo) continue;
    for (int stamp = 0; stamp < kDecodeStampLevels; ++stamp) {
      if (eq(R::stamp(d), stamp) == Truth::kNo) continue;
      ladder(R::d_v(d), 1, kDecodeWidths, kDecodeWidthCount, hole,
             [&](std::size_t rung) { out.arm({kDecodeWidths[rung], depth, stamp}); });
    }
  }
  return out;
}

constexpr DecodeArm decode_arm(const decode::Facts& d) { return decode_reach(d).one(); }

//: A point descriptor's step: its arm, the caller's value width, the read terms, the write heads, and at each storage
//: position from the outermost the declared level and the log2 of its width.
struct DecodeCall {
  DecodeArm arm;
  int channels, read_terms, total_bits;
  std::int64_t heads;
  int level[DecodeLayout::kMaxLevels], bits[DecodeLayout::kMaxLevels];

  //: A CTA an SM, and never more than the state has atoms.
  constexpr std::int64_t ctas(std::int64_t sms) const {
    const std::int64_t atoms = heads << (total_bits - DecodeLayout::kAtomBits);
    return atoms < sms ? atoms : sms;
  }
};

constexpr DecodeCall decode_call(const decode::Facts& d) {
  using R = decode::Reader;
  const Interval widths[] = {R::width_bits_1(d), R::width_bits_2(d), R::width_bits_3(d),
                             R::width_bits_4(d)};
  const Interval order[] = {R::stored_level_1(d), R::stored_level_2(d), R::stored_level_3(d),
                            R::stored_level_4(d)};
  DecodeCall call{decode_arm(d),
                  static_cast<int>(R::d_v(d).lo),
                  static_cast<int>(R::read_terms(d).lo),
                  0,
                  R::batch_heads(d).lo,
                  {},
                  {}};
  int used = 0;
  for (int at = 0; at < call.arm.depth; ++at) {
    const int level = static_cast<int>(order[at].lo) - 1;
    if (level < 0 || level >= call.arm.depth || (used & (1 << level))) return {};
    used |= 1 << level;
    call.level[at] = level;
    call.bits[at] = static_cast<int>(widths[level].lo);
    call.total_bits += call.bits[at];
  }
  return call;
}

}  // namespace fsla::plan
