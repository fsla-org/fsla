// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One warp scores all legal prefixes across the possible box doublings (docs/guides/blackwell/carry.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "carry_plan/blackwell/launch.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/warp.cuh"
#include "common/smem_layout.cuh"
#include "common/static_for.cuh"

namespace fsla::carry_plan::blackwell {

using Shape = std::uint32_t;

//: FIXED by the four levels sharing a warp of 32 lanes
inline constexpr int kPrefixes = ops::kBallotLanes / plan::kCarryMaxLevels;
//: A lane holds one level of kLaneTerms read terms, kWarpTerms apart.
inline constexpr int kWarpTerms = ops::kBallotLanes / plan::kCarryMaxLevels;
inline constexpr int kLaneTerms = plan::kMaxReadTerms / kWarpTerms;
static_assert(kLaneTerms * kWarpTerms == plan::kMaxReadTerms);
//: FIXED by the initial 16-digit batch line
inline constexpr int kSeedBits = 4;

__host__ __device__ constexpr int exponent(Shape shape, int level) {
  return (shape >> (8 * level)) & 255;
}

//: @region geometry
struct AccessOrder {
  Shape forward, inverse;

  template <int Depth>
  __device__ __forceinline__ Shape prefix(Shape box, int bits) const {
    const Shape ordered = ops::prmt(box, 0, forward);
    Shape tile = 0;
    static_for<Depth>([&](auto i) {
      const int used = min(bits, exponent(ordered, i));
      tile |= used << (8 * i);
      bits -= used;
    });
    constexpr Shape valid = ~Shape{0} >> (8 * (plan::kCarryMaxLevels - Depth));
    return ops::prmt(tile, 0, inverse) & valid;
  }

  __host__ __device__ constexpr int level(int rank) const { return (forward >> (rank * 4)) & 15; }
};

//: Distinct priorities include the storage position so rank is a permutation even on ties.
template <int Depth>
__device__ __forceinline__ AccessOrder rank_levels(int sum, int level, int lane) {
  const int key = ops::lane_broadcast(sum, level) * plan::kCarryMaxLevels - lane;
  int rank = 0;
  static_for<Depth>([&](auto i) { rank += ops::lane_broadcast(key, i) > key; });
  const Shape order = ops::lane_sum(lane < Depth ? level << (4 * rank) : 0);
  const Shape inverse = ops::lane_sum(lane < Depth ? rank << (4 * level) : 0);
  return {order, inverse};
}

struct Probability {
  //: FIXED by aligned digit widths through 256 and their powers starting at one
  static constexpr int kPowers = 9;
  static constexpr int kRows = (plan::kMaxReadTerms + 1) * plan::kCarryMaxLevels;
  static constexpr int kWriter = plan::kMaxReadTerms * plan::kCarryMaxLevels;

  float q[kRows][kPowers];

  __host__ __device__ __forceinline__ void fill(int index, int numerator) {
    float p = numerator * (1.0f / 256);
    q[index][0] = p;
#pragma unroll
    for (int i = 1; i < kPowers; ++i) {
      p *= 2.0f - p;
      q[index][i] = p;
    }
  }

  template <int Depth>
  __host__ __device__ __forceinline__ float visits(int start, Shape tile) const {
    float value = 1;
    static_for<Depth>([&](auto level) { value *= q[start + level][exponent(tile, level)]; });
    return value;
  }
};

struct ProbabilityTile;

struct Selection {
  float visits;
  Shape tile;

  __device__ __forceinline__ Selection from(int source) const {
    return {ops::lane_broadcast(visits, source), ops::lane_broadcast(tile, source)};
  }
};

struct Work {
  Selection fold, read;
};

struct Reuse {
  int writer, read;

  __device__ __forceinline__ float score(float visits, int volume, int cost) const {
    return visits * (cost + 2 * volume);
  }

  __device__ __forceinline__ float gain(const Work& prev, const Work& next) const {
    return writer * fmaxf(0.0f, prev.fold.visits - next.fold.visits)
           + read * fmaxf(0.0f, prev.read.visits - next.read.visits);
  }
};

__device__ __forceinline__ int cheapest(float score, int base) {
  float best = score;
#pragma unroll
  for (int step = 1; step < kPrefixes; step *= 2) best = fminf(best, ops::lane_xor(best, step));
  const auto matches = ops::lane_ballot(score == best);
  return base + ops::lowest_set_raw(matches >> base);
}

template <int Depth, class Policy>
struct Candidates {
  const Probability& table;
  AccessOrder fold, read;
  Policy policy;
  int read_terms, lane;

  __device__ __forceinline__ Work evaluate(Shape box, int log_volume) const {
    const int base = lane & -kPrefixes;
    const int bits = min(log_volume, kSeedBits + lane - base);
    const auto f = fold.prefix<Depth>(box, bits);
    const auto r = read.prefix<Depth>(box, bits);
    const float inv = __uint_as_float((127 - bits) << 23);
    const float writers = table.visits<Depth>(Probability::kWriter, f) * inv;
    float term_visits = table.visits<Depth>(0, r);
#pragma unroll 1
    for (int g = 1; g < read_terms; ++g)
      term_visits += table.visits<Depth>(g * plan::kCarryMaxLevels, r);
    term_visits *= inv;
    const int wi = cheapest(policy.score(writers, 1 << bits, policy.writer), base);
    const int ri = cheapest(policy.score(term_visits, 1 << bits, policy.read), base);
    return {Selection{writers, f}.from(wi), Selection{term_visits, r}.from(ri)};
  }
};

template <int Depth>
__device__ __forceinline__ int line_count(Shape tile) {
  int lines = 0;
  static_for<Depth>([&](auto i) { lines += max(1, (1 << exponent(tile, i)) >> kSeedBits); });
  return lines;
}

template <int Depth, int Share, int Window, class Bt, class Policy = Reuse>
__device__ __forceinline__ void select_geometry(const Arguments& args, int lane) {
  using Tiles = SmemLayout<Bt, 1, One<ProbabilityTile, Probability>>;
  auto& table = *Tiles::template get<ProbabilityTile>();
  constexpr plan::CarryPair layout{Share};
  constexpr int kLevels = plan::kCarryMaxLevels;

  const int level = lane % kLevels;
  const int read_terms = args.read_terms;
  const bool writer = lane < Depth;
  const auto term = [&](int i) { return lane / kLevels + i * kWarpTerms; };
  const auto live = [&](int row) { return row < read_terms && level < Depth; };
  int read_byte[kLaneTerms];
  static_for<kLaneTerms>([&](auto i) {
    const int row = term(i);
    read_byte[i] = live(row) ? args.density[row * Depth + level] : 0;
  });
  const int write_byte = writer ? args.density[read_terms * Depth + level] : 0;
  int sum = 0;
  static_for<kLaneTerms>([&](auto i) {
    const int row = term(i);
    const int r = live(row) ? (args.masks[row][level].words ? read_byte[i] + 1 : 256) : 0;
    if (live(row)) table.fill(row * kLevels + level, r);
    sum += r;
  });
  const int w = args.masks[read_terms][level].words ? write_byte + 1 : 256;
  if (writer) table.fill(Probability::kWriter + level, w);
  constexpr int kLanes = ops::kBallotLanes;
#pragma unroll
  for (int step = kLevels; step < kLanes; step *= 2) sum += ops::lane_xor(sum, step);

  const int axis = lane / kPrefixes;
  const int storage = args.order[level % Depth];
  const auto fold = rank_levels<Depth>(w, storage, lane);
  const auto read = rank_levels<Depth>(sum, storage, lane);
  const Policy policy{2 * args.channels, 4 * (args.channels + 1)};
  const Candidates<Depth, Policy> choices{table, fold, read, policy, read_terms, lane};

  Shape box = (kSeedBits << (8 * fold.level(0))) | (kSeedBits << (8 * read.level(0)));
  const int grow = args.order[axis % Depth];
  const int limit = ops::last_set(args.widths[grow]);
  const int total = ops::lane_sum(writer ? ops::last_set(args.widths[level]) : 0);
  const int target = layout.volume_bits(total);
  //: The box grown is the cluster's: a pair's volume times the cluster's pairs, within the leaves.
  //: A side's tile stays inside a pair's own box, so it is scored up to the pair's volume.
  const int region = min(total, target + args.cluster_bits - 1);
  int bits = fold.level(0) == read.level(0) ? kSeedBits : 2 * kSeedBits;
  ops::warp_sync();
  auto best = choices.evaluate(box, min(bits, target));
#pragma unroll 1
  for (; ops::lane_any(bits < region); ++bits) {
    const bool legal = axis < Depth && exponent(box, grow) < limit;
    const Shape next = box + (static_cast<Shape>(legal) << (8 * grow));
    const auto candidate = choices.evaluate(next, min(bits + 1, target));
    //: A gain is nonnegative, so an axis at its limit takes -1 with no branch in the loop.
    const int gain = __float_as_int(policy.gain(best, candidate)) | (static_cast<int>(legal) - 1);
    const int most = ops::lane_max(gain);
    const int winner = ops::lowest_set_raw(ops::lane_ballot(gain == most));
    box = ops::lane_broadcast(next, winner);
    best = {candidate.fold.from(winner), candidate.read.from(winner)};
  }

  const int f = line_count<Depth>(best.fold.tile);
  const int t = line_count<Depth>(best.read.tile);
  //: The cluster box cut the fold side's way is a pair's fold box; cut the read side's way, its
  //: read box. With one pair per cluster both are the cluster box.
  const Shape fold_box = fold.template prefix<Depth>(box, target);
  const Shape read_box = read.template prefix<Depth>(box, target);
  auto& out = *args.record;
  if (writer) {
    out.box[level] = 1 << exponent(fold_box, level);
    //: The pairs that hand rows to each other: a level both cuts split alike takes none across, so
    //: the published cluster box is the larger of the two boxes a level, within the box grown.
    out.cluster[level] = 1 << max(exponent(fold_box, level), exponent(read_box, level));
    out.read_box[level] = 1 << exponent(read_box, level);
    out.fold.order[level] = fold.level(level);
    out.read.order[level] = read.level(level);
    out.fold.extent[level] = 1 << exponent(best.fold.tile, level);
    out.read.extent[level] = 1 << exponent(best.read.tile, level);
  }
  if (lane == 0) {
    out.fold.lines = f;
    out.read.lines = t;
  }
  //: Geometry fields come from different lanes of this warp.
  ops::warp_sync();
  if (lane == 0) {
    constexpr int capacity = Bt::kTraits.caps.smem_per_cta_optin;
    const auto route = plan::carry_route<Depth, Share>(out, capacity);
    out.route = route;
    const int n = route.fragment();
    out.rings = {2, 2 * layout.steps(n), layout.kMaskBytes, n * layout.kK,
                 capacity - static_cast<int>(route.end)};
  }
  static_for<kLaneTerms>([&](auto i) {
    const int row = term(i);
    if (live(row)) out.range_base[row][level] = args.masks[row][level].digit_base;
  });
  if (writer) out.range_base[read_terms][level] = args.masks[read_terms][level].digit_base;
}

}  // namespace fsla::carry_plan::blackwell
