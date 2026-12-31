// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <bit>

#include "common/atoms/address.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"
#include "common/produce/routing.cuh"
#include "common/smem_layout.cuh"
#include "common/static_for.cuh"
#include "produce_prefill_backward/blackwell/launch.cuh"

namespace fsla::produce_prefill_backward::blackwell {

inline constexpr int kThreads = 4 * ops::kBallotLanes;
inline constexpr int kRows = PanelLayout::kRows;

template <int N>
__device__ __forceinline__ float tree(float (&x)[N]) {
  static_assert(std::has_single_bit(static_cast<unsigned>(N)));
  static_for<std::countr_zero(static_cast<unsigned>(N))>([&](auto depth) {
    constexpr int kHalf = N >> (1 + decltype(depth)::value);
    static_for<kHalf>([&](auto j) { x[j] += x[j + kHalf]; });
  });
  return x[0];
}

template <int Lanes, int N>
__device__ __forceinline__ float sum(float (&x)[N]) {
  float total = tree(x);
  static_for<std::countr_zero(static_cast<unsigned>(Lanes))>(
      [&](auto level) { total += ops::lane_xor(total, (Lanes / 2) >> decltype(level)::value); });
  return total;
}

//: Shift each subgroup's contiguous gain stores to its own interval of banks.
//: Each group applies the same permutation for every group of side indices.
template <int Groups>
__host__ __device__ constexpr int gain_index(int group, int side) {
  return side ^ (group * (kThreads / Groups) % ops::kBallotLanes);
}

template <int Lanes>
constexpr bool disjoint_gains() {
  constexpr int kGroups = kThreads / Lanes;
  for (int turn = 0; turn * Lanes < plan::ProduceLayout::kMaxGains; ++turn) {
    unsigned banks = 0;
    for (int thread = 0; thread < ops::kBallotLanes; ++thread) {
      const int side = thread % Lanes + turn * Lanes;
      if (turn && side >= plan::ProduceLayout::kMaxGains) continue;
      const int group = thread / Lanes;
      const int bank = gain_index<kGroups>(group, side);
      if (gain_index<kGroups>(group, bank) != side || (banks & (1u << bank))) return false;
      banks |= 1u << bank;
    }
  }
  return true;
}

template <bool Gain, int Groups, int Pitch>
__device__ __forceinline__ float combine(const float (&tile)[Groups][Pitch], int digit) {
  float parts[Groups];
  static_for<Groups>(
      [&](auto g) { parts[g] = tile[g][Gain ? gain_index<Groups>(g, digit) : digit]; });
  return tree(parts);
}

template <int Width>
struct Exchange {
  //: A load captures four contiguous FP32 cotangents and four digits of each byte plane.
  static constexpr int kVectors = Width / 4;
  static constexpr int kLanes = kVectors < ops::kBallotLanes ? kVectors : ops::kBallotLanes;
  static constexpr int kGroups = kThreads / kLanes;
  alignas(float4) float route[kGroups][Width];
  float gain[kGroups][ops::kBallotLanes];
};

template <int Cc, int Width>
__device__ __forceinline__ void activation_worker(const Activation& a) {
  using Storage = Exchange<Width>;
  constexpr int kLanes = Storage::kLanes;
  constexpr int kDigits = Width / kLanes;
  constexpr int kGainWords = (plan::ProduceLayout::kMaxGains + kLanes - 1) / kLanes;
  constexpr int kGroups = Storage::kGroups;
  static_assert(disjoint_gains<kLanes>());
  static_assert(kRows % kGroups == 0 && kDigits * kLanes == Width);
  using Card = arch::BuildTag<arch::Build{Cc}>;
  using Tile = One<Storage, Storage>;
  using Tiles = SmemLayout<Card, 1, Tile>;
  auto& shared = *Tiles::template get<Storage>();

  //: @region entry
  const unsigned chunk = a.jobs.quotient(blockIdx.z);
  const unsigned head = chunk * gridDim.y + blockIdx.y;
  if (head >= a.heads) return;
  const auto& s = a.solves[blockIdx.z - chunk * a.jobs.size];
  const unsigned tile = a.first_tile + blockIdx.x;
  const unsigned batch = a.sequence_tiles.quotient(tile);
  const unsigned writer = batch * a.heads + head;
  const unsigned first = (tile - batch * a.sequence_tiles.size) * kRows;
  const unsigned lane = threadIdx.x % kLanes;
  const unsigned group = threadIdx.x / kLanes;
  const unsigned copies = s.owner ? a.terms : 1;
  const unsigned plane = writer * copies + (s.owner ? s.owner - 1 : 0);
  const unsigned columns = a.routed + a.gain_count;
  const unsigned pitch_steps = a.pitch / PanelLayout::kStep;
  const auto head_offset = std::int64_t{head} * columns;
  const unsigned sides = ops::warp_uniform(s.uses);
  const bool project = a.z != nullptr;
  const bool route = a.route_bias != 0;
  const bool gain = ops::lane_any(a.gain_bias && s.first_level);
  const bool sparse = ops::lane_any(s.code != produce::kSoftmax);
  const bool root = ops::lane_any(s.code == produce::kEntmax15);
  const bool pull = ops::lane_any(project || route);
  const unsigned column = s.column;
  unsigned support[kDigits]{};
  if (!project && !route && !gain) return;
  float bias[kDigits]{};
  float gain_bias[kGainWords]{};

  //: @region issue
  struct Use {
    unsigned side;
    int slot;
    float factor, grad[kDigits];
  };

  auto issue = [&](unsigned side, int slot, const float* da, unsigned source, unsigned token) {
    Use u;
    u.side = side;
    u.slot = slot;
    const auto offset = std::int64_t{source * a.tokens + token} * Width + lane * 4;
    const unsigned gain_row = writer * a.gain_count + u.slot;
    const auto* gradient = reinterpret_cast<const std::uint32_t*>(da + offset);
    static_for<kDigits / 4>([&](auto v) {
      std::uint32_t parts[4];
      ops::load_global_words(gradient + v * kLanes * 4, parts);
      static_for<4>([&](auto j) { u.grad[v * 4 + j] = __uint_as_float(parts[j]); });
    });
    u.factor = 1.f;
    if (u.slot >= 0) {
      const auto* factor = a.gains + gain_row * a.tokens + token;
      u.factor =
          __uint_as_float(ops::load_global_u32(reinterpret_cast<const std::uint32_t*>(factor)));
    }
    return u;
  };
  auto first_use = [&](unsigned token) {
    return issue(s.first_side, s.first_slot, s.first_gradient, writer * s.first_stride, token);
  };
  //: One vector fits across turns alongside the Jacobian. A second
  //: vector would exceed the register budget of the widest worker.
  constexpr bool kSingleVector = kDigits == 4;
  Use held;
  if constexpr (kSingleVector) held = first_use(first + group);

#pragma unroll 1
  for (unsigned turn = 0; turn < kRows / kGroups; ++turn) {
    const unsigned row = turn * kGroups + group;
    //: @region restore
    const unsigned token = first + row;
    if constexpr (!kSingleVector) held = first_use(token);
    const bool live = token < a.logical;
    const auto base = std::int64_t{plane * a.tokens + token} * Width + lane * 4;
    const auto scale = writer * s.maximum_stride * a.tokens + token;

    //: All rows in a turn use the same word. Refresh at each 32-token boundary.
    if (sparse && turn % (ops::kBallotLanes / kGroups) == 0) {
      const auto mask =
          std::int64_t{(writer * a.tokens + token) / ops::kBallotLanes} * Width + lane * 4;
      const auto* words = ops::pin_address(s.support + mask);
      static_for<kDigits / 4>([&](auto v) {
        std::uint32_t bits[4];
        ops::load_global_words(words + v * kLanes * 4, bits);
        static_for<4>([&](auto j) { support[v * 4 + j] = bits[j]; });
      });
    }
    const auto out =
        std::int64_t{blockIdx.x * kRows + row} * pitch_steps * PanelLayout::kStep + head_offset;
    const float maximum = s.maximum[scale];
    float p[kDigits], dp[kDigits]{};
    bool active[kDigits];
    static_for<kDigits / 4>([&](auto v) {
      const auto at = base + v * kLanes * 4;
      const auto high = *reinterpret_cast<const uchar4*>(s.hi + at);
      const auto low = *reinterpret_cast<const char4*>(s.lo + at);
      const unsigned char digits[]{high.x, high.y, high.z, high.w};
      const signed char residuals[]{low.x, low.y, low.z, low.w};
      static_for<4>([&](auto part) {
        constexpr int j = decltype(v)::value * 4 + decltype(part)::value;
        const float hi = digits[part];
        const float lo = residuals[part];
        p[j] = __fmaf_rn(lo, 1.f / 254.f, hi) * (maximum * (1.f / 255.f));
        const bool bit = (support[j] >> (token % ops::kBallotLanes)) & 1u;
        const bool contributes = s.code == produce::kSparsemax || p[j] != 0.f;
        const unsigned digit = (lane + v * kLanes) * 4 + part;
        active[j] = live && digit < s.width && (!sparse || bit) && contributes;
      });
    });

    //: @region uses
    auto consume = [&](const Use& u) {
      const int slot = u.slot;
      const unsigned side = u.side;
      const float factor = u.factor;
      float dot[kDigits];
      static_for<kDigits>([&](auto j) {
        //: A masked gradient can overflow during scaling even when its factor is zero.
        const float input = active[j] ? u.grad[j] : 0.f;
        if (pull) dp[j] = __fmaf_rn(input, u.factor, dp[j]);
        dot[j] = input * p[j];
      });
      if (ops::lane_any(slot >= 0 && (project || gain))) {
        const float derivative = sum<kLanes>(dot) * -expm1f(-factor);
        const float dg = live ? derivative : 0.f;
        const bool owns = lane == side % kLanes;
        if (project)
          ops::store_global_u16_if(a.z + out + a.routed + slot, ops::pack_bf16x2(dg, dg), owns);
        static_for<kGainWords>(
            [&](auto j) { gain_bias[j] += side == lane + j * kLanes ? dg : 0.f; });
      }
    };
#pragma unroll 1
    for (unsigned rest = sides & (sides - 1); rest; rest &= rest - 1) {
      consume(held);
      const unsigned side = ops::lowest_set_raw(rest);
      held = issue(side, s.first_level ? a.slots[side] : -1, s.d_read, writer * a.terms + side - 1,
                   token);
    }
    consume(held);
    //: The subgroup has captured every side. Reuse its input registers for the
    //: next row while this row finishes the Jacobian and publishes its digits.
    if constexpr (kSingleVector) {
      if (turn + 1 < kRows / kGroups) held = first_use(token + kGroups);
    }

    //: @region pullback
    if (pull) {
      float weight[kDigits], mass[kDigits], product[kDigits];
      static_for<kDigits>([&](auto j) {
        float w = p[j];
        if (sparse) w = root ? ops::sqrt_approx(p[j]) : 1.f;
        weight[j] = active[j] ? w : 0.f;
        mass[j] = weight[j];
        product[j] = weight[j] * dp[j];
      });
      float mean = tree(product);
      float total = tree(mass);
      static_for<std::countr_zero(static_cast<unsigned>(kLanes))>([&](auto level) {
        constexpr int kDistance = (kLanes / 2) >> decltype(level)::value;
        mean += ops::lane_xor(mean, kDistance);
        if (sparse) total += ops::lane_xor(total, kDistance);
      });
      if (sparse) mean *= ops::rcp_rn_positive(total > 0.f ? total : 1.f);
      //: One quartet can publish aligned pairs with one edge check.
      //: With two quartets the extra packing and edge instructions cost
      //: more than the stores they save. Publish each digit as it retires.
      auto* destination = project ? ops::pin_address(a.z + out + column) : nullptr;
      float dz[kDigits];
      static_for<kDigits>([&](auto j) {
        dz[j] = active[j] ? weight[j] * (dp[j] - mean) : 0.f;
        if (route) bias[j] += dz[j];
        if constexpr (!kSingleVector) {
          const unsigned digit = (lane + (j / 4) * kLanes) * 4 + j % 4;
          if (project && digit < s.width) destination[digit] = ops::pack_bf16x2(dz[j], dz[j]);
        }
      });
      if constexpr (kSingleVector) {
        if (ops::lane_any(project)) {
          constexpr unsigned kKeep = 0x3210u, kShift = 0x5432u;
          const unsigned digit = lane * 4;
          const unsigned odd = (head_offset + column) & 1u;
          const auto low = ops::pack_bf16x2(dz[0], dz[1]);
          const auto high = ops::pack_bf16x2(dz[2], dz[3]);
          const auto pair = ops::prmt(low, high, odd ? kShift : kKeep);
          const unsigned start = digit + odd;
          if (odd && digit < s.width) destination[digit] = low;
          if (start + 1 < s.width) *reinterpret_cast<std::uint32_t*>(destination + start) = pair;
          if (start + 1 == s.width) destination[start] = pair;
          const bool whole = !odd && digit + 3 < s.width;
          const bool single = odd ? digit + 3 < s.width : digit + 3 == s.width;
          if (whole) *reinterpret_cast<std::uint32_t*>(destination + digit + 2) = high;
          if (single) destination[start + 2] = odd ? high >> 16 : high;
        }
      }
      if (project && s.clears_tail && head + 1 == a.heads) {
        constexpr int kTail = PanelLayout::kStep;
        static_for<(kTail + kLanes - 1) / kLanes>([&](auto j) {
          const unsigned extra = lane + j * kLanes;
          if (extra < a.pitch - std::int64_t{a.heads} * columns) a.z[out + columns + extra] = 0;
        });
      }
    }
  }

  //: @region partials
  if (!route && !gain) return;
  if (route) {
    static_for<kDigits / 4>([&](auto v) {
      constexpr int j = decltype(v)::value * 4;
      reinterpret_cast<float4*>(shared.route[group])[lane + v * kLanes] =
          float4{bias[j], bias[j + 1], bias[j + 2], bias[j + 3]};
    });
  }
  if (gain) {
    static_for<kGainWords>([&](auto j) {
      const unsigned side = lane + j * kLanes;
      if (side < plan::ProduceLayout::kMaxGains)
        shared.gain[group][gain_index<kGroups>(group, side)] = gain_bias[j];
    });
  }
  //: All groups publish once. No writer reuses this storage.
  ops::rendezvous();
  const auto writer_tile = std::int64_t{blockIdx.x * a.heads + head};
  auto* partial = a.partials + writer_tile * (a.route_bias + a.gain_bias);
  if (route) {
    static_for<(Width + kThreads - 1) / kThreads>([&](auto j) {
      const unsigned digit = threadIdx.x + j * kThreads;
      if (digit < s.width) partial[column + digit] = combine<false>(shared.route, digit);
    });
  }
  const unsigned side = threadIdx.x;
  if (gain && side <= a.terms && (s.uses & (1u << side)) && a.slots[side] >= 0)
    partial[a.route_bias + a.slots[side]] = combine<true>(shared.gain, side);
}

}  // namespace fsla::produce_prefill_backward::blackwell
