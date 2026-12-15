// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Disjoint strips of the token-packed masks (docs/guides/blackwell/carry.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "carry_plan/blackwell/launch.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/warp.cuh"
#include "common/structure_switch.cuh"

namespace fsla::carry_plan::blackwell {

//: @region ranges
struct Strip {
  static constexpr int kVector = sizeof(uint4) / sizeof(std::uint32_t);
  static constexpr int kHalf = ops::kBallotLanes * kVector;
  static constexpr int kWords = 2 * kHalf;

  uint4 lo, hi;

  __device__ static __forceinline__ Strip load(const std::uint32_t* plane, std::uint64_t start,
                                               std::uint64_t count) {
    return {start < count ? ops::load_vec16(plane + start) : uint4{},
            start + kHalf < count ? ops::load_vec16(plane + start + kHalf) : uint4{}};
  }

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
        if (active) *reinterpret_cast<uint2*>(dest + offset) = data;
      } else {
        const auto bits = combine<Extent / kVector>(data.x);
        if (active) dest[offset] = bits;
      }
    }

    template <bool Tail>
    __device__ __forceinline__ void store(std::uint32_t* dest, bool leader,
                                          std::uint64_t left) const {
      if constexpr (Extent == kWords) {
        if (leader) *dest = a.x;
      } else {
        emit(a, dest, 0, leader && (!Tail || left > 0));
        emit(b, dest, kHalf / Extent, leader && (!Tail || left > kHalf));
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
      start += stride;
    }
    if (block < count) {
      const auto tail = Strip::load(plane, start, count);
      const auto left = start < count ? count - start : 0;
      tail.reduce<Extent>().template store<true>(out + (left ? start / Extent : 0), leader, left);
    }
  }
};

__device__ __forceinline__ void write_ranges(const Arguments& args, int plane, std::uint64_t first,
                                             std::uint64_t stride, int lane) {
  if (plane >= args.planes) return;
  const int slot = args.slots[plane];
  const int row = slot / plan::kCarryMaxLevels;
  const int level = slot % plan::kCarryMaxLevels;
  const auto& traversal = row == args.read_terms ? args.record->fold : args.record->read;
  const int extent = ops::warp_uniform(traversal.extent[level]);
  const auto& mask = args.masks[row][level];
  const auto words = mask.count;
  if (first >= words || extent == 1) return;
  const RangeWork work{mask.words, mask.output, words, first, stride, lane};
  constexpr int kCases = 8;
  static_assert((1 << kCases) == Strip::kWords);
  uniform_switch<kCases>(ops::last_set(extent) - 1,
                         [&](auto index) { work.run<2 << decltype(index)::value>(); });
}

}  // namespace fsla::carry_plan::blackwell
