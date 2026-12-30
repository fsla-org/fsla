// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Rank level traversals and score projected mask visits for candidate tiles.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"
#include "common/static_for.cuh"
#include "plan/carry_plan.h"

namespace fsla::carry::planning {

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

}  // namespace fsla::carry::planning
