// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The intra's two memories and what its launch decides of a call (docs/guides/blackwell/intra.md).
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define FSLA_INTRA_LAYOUT_FN __host__ __device__
#else
#define FSLA_INTRA_LAYOUT_FN
#endif

namespace fsla::plan {

//: What the launch decides of a call (docs/guides/blackwell/intra.md#launch-decisions).
struct IntraFit {
  int term_slices, in_hand, groups, swapped, stage_bytes, pair_stages, depth;

  FSLA_INTRA_LAYOUT_FN constexpr bool operator==(const IntraFit& o) const {
    return term_slices == o.term_slices && in_hand == o.in_hand && groups == o.groups
           && swapped == o.swapped && stage_bytes == o.stage_bytes && pair_stages == o.pair_stages
           && depth == o.depth;
  }
};

//: The bytes of shared memory the two rings may take: its own type, never a bare count.
struct RingBytes {
  std::int64_t value;
};

struct IntraLayout {
  //: the stored width, the digits of the arm's widest level and its depth
  int channels, widest, levels;

  //: FIXED by the bundle: a routing tile's tokens
  static constexpr int kWriteTile = 64;
  static constexpr int kReadBlock = 2 * kWriteTile;
  //: FIXED by the bundle: a row's largest digit, the digits' unit its inverse
  static constexpr double kDigitMost = 255.0;
  //: FIXED by the bundle: a digit block
  static constexpr int kBlockDigits = 16;
  static constexpr int kSliceDigits = 2 * kBlockDigits;
  static constexpr int kSliceColumns = kSliceDigits / static_cast<int>(sizeof(std::uint32_t));
  //: FIXED by the smallest BF16 N increment of the value step
  static constexpr int kMass = 8;
  //: FIXED by the BF16 step's K: the write tokens a value step contracts
  static constexpr int kStepTokens = 16;
  static constexpr int kValueSteps = kWriteTile / kStepTokens;
  static constexpr int kStepColumns = kStepTokens / 2;
  //: FIXED by the SM100 single-CTA tensor memory allocation
  static constexpr int kColumns = 512;
  //: FIXED by the family spec: a pair of levels a set
  static constexpr int kScoreTiles = 2;
  //: FIXED by the family spec: the most sets of score tiles, and of weights, an arm holds
  static constexpr int kMostSets = 2;
  //: FIXED by the family spec: one slot stepped while the other is filled
  static constexpr int kSwapSlots = 2;
  //: FIXED by the 128-byte swizzle: a token line of a value slice
  static constexpr int kLineBytes = 128;
  static constexpr int kSliceChannels = kLineBytes / static_cast<int>(sizeof(std::uint16_t));
  static constexpr int kSliceBytes = kWriteTile * kLineBytes;
  //: FIXED by the tensor step: the lines of a core matrix
  static constexpr int kCoreLines = 8;
  //: FIXED by the controls tile: the tile pairs a ring's barriers are declared for
  static constexpr int kMaxDepth = 8;
  //: FIXED by the family spec: the tile pairs a ring holds at least
  static constexpr int kLeastDepth = 2;
  //: FIXED by the prefill descriptor schema: a call's levels
  static constexpr int kMaxLevels = 4;
  //: FIXED by the prefill descriptor schema: a level's digits
  static constexpr int kMaxWidth = 256;
  static constexpr int kMaxSteps = kMaxWidth / kSliceDigits;

  //: A call whose every level has 16 digits has its write rows widened to BF16 in their stage: this many times the bytes.
  FSLA_INTRA_LAYOUT_FN static constexpr int widened(int widest) {
    return widest > kBlockDigits ? 1 : 2;
  }

  //: Two sets of score tiles and one of weights where a term of the arm's widest levels still fits beside them: the
  //: scale warps load one pair of levels while the next is stepped. Elsewhere one set, and weights a tile pair ahead.
  FSLA_INTRA_LAYOUT_FN constexpr bool paired() const {
    const int taken = kMostSets * kScoreTiles * kWriteTile + kWriteTile / 2 + channels + kMass;
    return (kColumns - taken) / kSliceColumns
           >= levels * ((widest + kSliceDigits - 1) / kSliceDigits);
  }

  FSLA_INTRA_LAYOUT_FN constexpr int score_sets() const { return paired() ? 2 : 1; }

  FSLA_INTRA_LAYOUT_FN constexpr int weight_sets() const { return paired() ? 1 : 2; }

  FSLA_INTRA_LAYOUT_FN constexpr int score(int tile) const { return tile * kWriteTile; }

  FSLA_INTRA_LAYOUT_FN constexpr int weights(int set) const {
    return score_sets() * kScoreTiles * kWriteTile + set * (kWriteTile / 2);
  }

  FSLA_INTRA_LAYOUT_FN constexpr int accumulator() const { return weights(weight_sets()); }

  FSLA_INTRA_LAYOUT_FN constexpr int slice(int index) const {
    return accumulator() + channels + kMass + index * kSliceColumns;
  }

  FSLA_INTRA_LAYOUT_FN constexpr int room() const { return (kColumns - slice(0)) / kSliceColumns; }

  FSLA_INTRA_LAYOUT_FN constexpr int value_slices() const {
    return (channels + kSliceChannels - 1) / kSliceChannels;
  }

  //: At a stored width that fills half a slice, where a token line of the last slice holds its mass columns: the 16
  //: bytes past its channels, at the copy's swizzled place.
  FSLA_INTRA_LAYOUT_FN constexpr unsigned mass_place(unsigned line) const {
    const unsigned chunk =
        static_cast<unsigned>(channels % kSliceChannels / kMass) ^ (line % kCoreLines);
    return (value_slices() - 1) * kSliceBytes + line * kLineBytes
           + chunk * (kLineBytes / kCoreLines);
  }

  //: A values stage is its slices, the ones a slice past the last and the write factors' line group.
  FSLA_INTRA_LAYOUT_FN constexpr int ones() const { return value_slices() * kSliceBytes; }

  FSLA_INTRA_LAYOUT_FN constexpr int factors() const { return ones() + kSliceBytes; }

  FSLA_INTRA_LAYOUT_FN constexpr int values_stage() const {
    return factors() + kCoreLines * kLineBytes;
  }

  FSLA_INTRA_LAYOUT_FN constexpr int values_copied() const {
    return ones() + kWriteTile * static_cast<int>(sizeof(float));
  }

  FSLA_INTRA_LAYOUT_FN constexpr int pair_bound() const {
    return kWriteTile * kMaxLevels * kMaxWidth + values_stage();
  }

  //: The split into groups that moves the fewest bytes a tile pair, the larger group on a tie.
  FSLA_INTRA_LAYOUT_FN constexpr IntraFit fit(const int* widths, int levels, int terms,
                                              RingBytes ring) const {
    int digits = 0, slices = 0, widest = 0, level = 0;
    for (int l = 0; l < levels; ++l) {
      digits += widths[l];
      slices += (widths[l] + kSliceDigits - 1) / kSliceDigits;
      level = widths[l] > level ? widths[l] : level;
      const int pair = widths[l] + (l % 2 ? widths[l - 1] : 0);
      widest = pair > widest ? pair : widest;
    }
    IntraFit out{slices, 1, terms, 0, 0, 0, 0};
    std::int64_t least = -1;
    for (int in_hand = 1; in_hand <= terms; ++in_hand) {
      const int groups = (terms + in_hand - 1) / in_hand;
      const int need = in_hand * slices;
      const int swapped = need <= room() ? 0 : need - (room() - kSwapSlots);
      const std::int64_t again = std::int64_t{swapped} * kReadBlock * kSliceDigits;
      const std::int64_t moved = groups * (kWriteTile * digits + values_copied() + again);
      if (least < 0 || moved <= least) {
        least = moved;
        out.in_hand = in_hand, out.groups = groups, out.swapped = swapped;
      }
    }
    const bool alone = out.in_hand == 1;
    out.pair_stages = alone ? (levels + 1) / 2 : 1;
    out.stage_bytes = widened(level) * kWriteTile * (alone ? widest : digits);
    const std::int64_t held = ring.value / (out.pair_stages * out.stage_bytes + values_stage());
    out.depth = static_cast<int>(held < kMaxDepth ? held : kMaxDepth);
    return out;
  }
};

//: The fit of six calls, held to the schedule replay's.
namespace intra_fit_proof {
struct Call {
  int channels, widest, levels, terms, widths[4];
  IntraFit fit;
};

inline constexpr Call kCalls[] = {
    {64, 256, 2, 1, {256, 256}, {16, 1, 1, 0, 32768, 1, 4}},
    {64, 256, 2, 4, {256, 256}, {16, 1, 4, 0, 32768, 1, 4}},
    {64, 16, 4, 1, {16, 16, 16, 16}, {4, 1, 1, 0, 4096, 2, 8}},
    {128, 256, 4, 1, {256, 256, 256, 256}, {32, 1, 1, 11, 32768, 2, 2}},
    {64, 128, 3, 1, {16, 128, 32}, {6, 1, 1, 0, 9216, 2, 6}},
    {64, 64, 1, 31, {64}, {2, 9, 4, 0, 4096, 1, 8}},
};

constexpr bool holds() {
  const RingBytes ring{std::int64_t{IntraLayout::kSliceBytes} * 28 + IntraLayout::kSliceBytes / 16};
  for (const auto& call : kCalls)
    if (!(IntraLayout{call.channels, call.widest, call.levels}.fit(call.widths, call.levels,
                                                                   call.terms, ring)
          == call.fit))
      return false;
  return true;
}

static_assert(holds(), "the intra's fit differs from the schedule replay's");
}  // namespace intra_fit_proof

}  // namespace fsla::plan
