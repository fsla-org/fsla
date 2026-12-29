// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One warp scores all legal prefixes across the possible box doublings (docs/guides/blackwell/carry.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "carry_plan/blackwell/launch.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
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
  __host__ __device__ __forceinline__ float visits(int start, Shape tile,
                                                   [[maybe_unused]] unsigned base) const {
    float value = 1;
    static_for<Depth>([&](auto level) {
      const auto col = exponent(tile, level);
#ifdef __CUDA_ARCH__
      value *= ops::load_shared_f32(base + sizeof(float) * ((start + level) * kPowers + col));
#else
      value *= q[start + level][col];
#endif
    });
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
  //: FIXED by the reuse policy. Equal gains share a bucket for four doublings.
  static constexpr int kGrowthBucketBits = 4;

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
  unsigned base_address;
  AccessOrder fold, read;
  Policy policy;
  int read_terms, lane;

  __device__ __forceinline__ Work evaluate(Shape box, int log_volume) const {
    const int base = lane & -kPrefixes;
    const int bits = min(log_volume, kSeedBits + lane - base);
    const auto f = fold.prefix<Depth>(box, bits);
    const auto r = read.prefix<Depth>(box, bits);
    const float inv = __uint_as_float((127 - bits) << 23);
    const float writers = table.visits<Depth>(Probability::kWriter, f, base_address) * inv;
    float term_visits = table.visits<Depth>(0, r, base_address);
#pragma unroll 1
    for (int g = 1; g < read_terms; ++g)
      term_visits += table.visits<Depth>(g * plan::kCarryMaxLevels, r, base_address);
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
  Probability& table = *Tiles::template get<ProbabilityTile>();
  using Storage = plan::CarryShapeLayout<Share>;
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
  const AccessOrder fold = rank_levels<Depth>(w, storage, lane);
  const AccessOrder read = rank_levels<Depth>(sum, storage, lane);
  const Policy policy{2 * args.channels, 4 * (args.channels + 1)};
  const auto base_address = ops::taken_here(ops::smem_addr(&table));
  const Candidates<Depth, Policy> choices{table,  base_address, fold, read,
                                          policy, read_terms,   lane};

  Shape box = (kSeedBits << (8 * fold.level(0))) | (kSeedBits << (8 * read.level(0)));
  const int grow = args.order[axis % Depth];
  const int limit = ops::last_set(args.widths[grow]);
  const int total = ops::lane_sum(writer ? ops::last_set(args.widths[level]) : 0);
  const int target = min(total, int(Storage::kVolumeBits));
  int bits = fold.level(0) == read.level(0) ? kSeedBits : 2 * kSeedBits;
  ops::warp_sync();
  auto best = choices.evaluate(box, min(bits, target));
#pragma unroll 1
  for (; ops::lane_any(bits < target); ++bits) {
    const int extent_bits = exponent(box, grow);
    const bool legal = axis < Depth && extent_bits < limit;
    const Shape next = box + (static_cast<Shape>(legal) << (8 * grow));
    const auto candidate = choices.evaluate(next, min(bits + 1, target));
    //: A gain is nonnegative, so an axis at its limit takes -1 with no branch in the loop.
    const int gain = __float_as_int(policy.gain(best, candidate)) | (static_cast<int>(legal) - 1);
    const int most = ops::lane_max(gain);
    //: A tied axis in a smaller bucket wins. Zero excludes every lesser gain.
    static_assert(Policy::kGrowthBucketBits > 0);
    const int bucket = extent_bits / Policy::kGrowthBucketBits;
    const int priority = gain == most ? Probability::kPowers - bucket : 0;
    const int highest = ops::lane_max(priority);
    const int winner = ops::lowest_set_raw(ops::lane_ballot(priority == highest));
    box = ops::lane_broadcast(next, winner);
    best = {candidate.fold.from(winner), candidate.read.from(winner)};
  }

  //: One lane per pair of disjoint topology prefixes. Their union covers an
  //: aligned group and each side retains the low digits of the other prefix.
  Shape read_box = box;
  unsigned group = 1;
  if (ops::lane_all(args.cluster > 1)) {
    const unsigned log_group = 1 + lane / kPrefixes;
    const unsigned fb = kSeedBits + lane % kPrefixes;
    const unsigned rb = Storage::kVolumeBits + log_group - min(fb, 7u);
    Shape topology = 0;
    int old_f = 0, old_r = 0;
    static_for<Depth>([&](auto i) {
      topology |= Shape(ops::last_set(args.widths[i])) << (8 * i);
      old_f += exponent(best.fold.tile, i);
      old_r += exponent(best.read.tile, i);
    });
    const Shape ft = fold.prefix<Depth>(topology, fb);
    const Shape rt = read.prefix<Depth>(topology, rb);
    bool legal = (1u << log_group) <= args.cluster && fb <= 7 && rb >= kSeedBits && rb <= 8;
    static_for<Depth>([&](auto i) { legal &= !exponent(ft, i) || !exponent(rt, i); });
    const float fv = table.visits<Depth>(Probability::kWriter, ft, base_address)
                     * __uint_as_float((127 - fb) << 23);
    float rv = table.visits<Depth>(0, rt, base_address);
#pragma unroll 1
    for (int j = 1; j < read_terms; ++j) rv += table.visits<Depth>(j * kLevels, rt, base_address);
    rv *= __uint_as_float((127 - rb) << 23);
    const auto score = [&](float v, int bits, int cost) {
      return policy.score(v, 1 << bits, cost + Depth * plan::CarryLayout::kUnit);
    };
    const float local =
        score(best.fold.visits, old_f, policy.writer) + score(best.read.visits, old_r, policy.read);
    const float remote = (Storage::kImageBytes / float(Storage::kVolume * Window))
                         * (1.0f - __uint_as_float((127 - log_group) << 23));
    const float cost = score(fv, fb, policy.writer) + score(rv, rb, policy.read) + remote;
    const int gain = legal && cost < local ? __float_as_int(local - cost) : 0;
    const int most = ops::lane_max(gain);
    const int chosen = ops::lowest_set_raw(ops::lane_ballot(gain == most));
    const Shape x = ops::lane_broadcast(ft, chosen);
    const Shape y = ops::lane_broadcast(rt, chosen);
    const int cut = 1 + chosen / kPrefixes;
    const auto own_f =
        x | read.prefix<Depth>(y, int(Storage::kVolumeBits) - (kSeedBits + chosen % kPrefixes));
    const auto own_r = y | fold.prefix<Depth>(x, kSeedBits + chosen % kPrefixes - cut);
    if (most) {
      box = own_f;
      read_box = own_r;
      best.fold.tile = x;
      best.read.tile = y;
      group = 1u << cut;
    }
  }
  const int f = line_count<Depth>(best.fold.tile);
  const int t = line_count<Depth>(best.read.tile);
  auto& out = *args.record;
  if (writer) {
    out.box[level] = 1 << exponent(box, level);
    out.read_box[level] = 1 << exponent(read_box, level);
    out.fold.order[level] = fold.level(level);
    out.read.order[level] = read.level(level);
    out.fold.extent[level] = 1 << exponent(best.fold.tile, level);
    out.read.extent[level] = 1 << exponent(best.read.tile, level);
  }
  if (lane == 0) {
    out.group = group;
    out.reserved[0] = out.reserved[1] = 0;
    out.fold.lines = f;
    out.read.lines = t;
  }
  //: Geometry fields come from different lanes of this warp.
  ops::warp_sync();
  if (lane == 0) {
    static_assert(Bt::kTraits.caps.smem_per_cta_optin >= plan::CarryBlock::kRequiredBytes);
    const auto route = plan::carry_route<Depth, Share>(out);
    out.route = route;
  }
  static_for<kLaneTerms>([&](auto i) {
    const int row = term(i);
    if (live(row)) out.range_base[row][level] = args.masks[row][level].digit_base;
  });
  if (writer) out.range_base[read_terms][level] = args.masks[read_terms][level].digit_base;
}

}  // namespace fsla::carry_plan::blackwell
