// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Disjoint strips of the token-packed masks (docs/guides/blackwell/carry.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "carry_plan/blackwell/launch.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"
#include "common/structure_switch.cuh"

namespace fsla::carry_plan::blackwell {

//: @region ranges
struct Strip {
  static constexpr int kVector = sizeof(uint4) / sizeof(std::uint32_t);
  static constexpr int kHalf = ops::kBallotLanes * kVector;
  static constexpr int kWords = 2 * kHalf;

  uint4 lo, hi;

  template <int Lanes>
  __device__ static __forceinline__ std::uint32_t combine(std::uint32_t x) {
    if constexpr (Lanes == ops::kBallotLanes) {
      return ops::warp_or(x);
    } else if constexpr (Lanes > 1) {
      return combine<Lanes / 2>(x | ops::lane_xor(x, Lanes / 2));
    } else {
      return x;
    }
  }

  template <int Extent>
  struct Result {
    uint2 a, b;

    __device__ static __forceinline__ uint2 local(uint4 x) {
      if constexpr (Extent == 2) return {x.x | x.y, x.z | x.w};
      return {x.x | x.y | x.z | x.w, 0};
    }

    __device__ static __forceinline__ void emit(uint2 data, std::uint32_t* dest, int offset,
                                                bool active) {
      if constexpr (Extent == 2) {
        ops::store_global_u64_if(dest + (active ? offset : 0), data, active);
      } else {
        const auto bits = combine<Extent / kVector>(data.x);
        ops::store_global_u32_if(dest + (active ? offset : 0), bits, active);
      }
    }

    template <bool Tail>
    __device__ __forceinline__ void store(std::uint32_t* dest, bool leader, unsigned left) const {
      if constexpr (Extent == kWords) {
        ops::store_global_u32_if(dest, a.x, leader);
      } else {
        emit(a, dest, 0, leader & (!Tail || left > 0));
        emit(b, dest, kHalf / Extent, leader & (!Tail || left > kHalf));
      }
    }
  };

  template <int Extent>
  __device__ __forceinline__ Result<Extent> reduce() const {
    if constexpr (Extent == kWords) {
      return {{ops::warp_or(lo.x | lo.y | lo.z | lo.w | hi.x | hi.y | hi.z | hi.w), 0}, {}};
    } else {
      return {Result<Extent>::local(lo), Result<Extent>::local(hi)};
    }
  }
};

struct RangeWork {
  const std::uint32_t* plane;
  std::uint32_t* out;
  std::uint64_t count, first, stride;
  int lane;

  template <int Extent>
  __device__ __forceinline__ void run() const {
    static_assert(Extent >= 2 && Extent <= Strip::kWords);
    auto start = first + lane * Strip::kVector;
    auto block = first;
    const bool leader = (lane * Strip::kVector & (Extent - 1)) == 0;
    if (block + Strip::kWords <= count) {
      auto* dest = out + start / Extent;
      Strip held{ops::load_vec16(plane + start), ops::load_vec16(plane + start + Strip::kHalf)};
      block += stride;
#pragma unroll 1
      for (; block + Strip::kWords <= count; block += stride) {
        const auto ready = held.reduce<Extent>();
        start += stride;
        held = {ops::load_vec16(plane + start), ops::load_vec16(plane + start + Strip::kHalf)};
        ready.template store<false>(dest, leader, 0);
        dest += stride / Extent;
      }
      held.reduce<Extent>().template store<false>(dest, leader, 0);
    }
    //: A writer holds a whole number of extents. Only the last
    //: partial strip needs predicates and it has fewer than 256 words.
    if constexpr (Extent < Strip::kWords) {
      if (block < count) {
        const unsigned tail = count - block;
        const unsigned lo = lane * Strip::kVector;
        const unsigned hi = lo + Strip::kHalf;
        const auto* input = plane + block;
        const Strip held{ops::load_global_vector_if(input + (lo < tail ? lo : 0), lo < tail),
                         ops::load_global_vector_if(input + (hi < tail ? hi : 0), hi < tail)};
        const unsigned left = tail - min(lo, tail);
        auto* dest = out + block / Extent + (left ? lo / Extent : 0);
        held.reduce<Extent>().template store<true>(dest, leader, left);
      }
    }
    //: Rejoin the lanes of the final strip before switching writer extents.
    ops::warp_sync();
  }
};

__device__ __forceinline__ void write_ranges(const Arguments& args, unsigned writer_first,
                                             unsigned writer_step, int plane, std::uint64_t first,
                                             std::uint64_t stride, int lane) {
  if (plane >= args.planes) return;
  const int slot = args.slots[plane];
  const int row = slot / plan::kCarryMaxLevels;
  const int level = slot % plan::kCarryMaxLevels;
  const auto& mask = args.masks[row][level];
  const auto words = mask.writer_words;
  if (first >= words) return;
#pragma unroll 1
  for (unsigned writer = writer_first; writer < args.writers; writer += writer_step) {
    const auto& record = args.records[writer];
    const auto& traversal = row == args.read_terms ? record.fold : record.read;
    const int extent = ops::warp_uniform(traversal.extent[level]);
    if (extent == 1) continue;
    //: Compress within each writer. Its neighbor can have a different extent.
    const auto offset = (std::uint64_t{writer} * args.token_words)
                        << ops::last_set(args.widths[level]);
    const RangeWork work{mask.words + offset, mask.output + offset, words, first, stride, lane};
    constexpr int kCases = 8;
    static_assert((1 << kCases) == Strip::kWords);
    uniform_switch<kCases>(ops::last_set(extent) - 1,
                           [&](auto index) { work.run<2 << decltype(index)::value>(); });
  }
}

}  // namespace fsla::carry_plan::blackwell
