// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Projected ranges and independent per-digit membership share a strip assignment.
#pragma once

#include "carry_backward_plan/blackwell/launch.cuh"
#include "common/carry/ranges.cuh"
#include "common/static_for.cuh"
#include "common/structure_switch.cuh"

namespace fsla::carry_backward_plan::blackwell {

using carry::planning::RangeWork;
using carry::planning::Strip;

//: A half warp exchanges one digit bit with one token bit at each step.
//: Bits t and t+16 of each word move together in the two halfwords.
__device__ __forceinline__ std::uint32_t transpose(std::uint32_t word, int lane) {
  static_for<4>([&](auto i) {
    constexpr int delta = 1 << i;
    constexpr unsigned low = ~0u / ((1u << delta) + 1);
    const bool upper = (lane & delta) != 0;
    const auto take = upper ? low : ~low;
    const auto send = upper ? word << delta : word >> delta;
    const auto other = ops::lane_xor(send, delta);
    word = (word & ~take) | (other & take);
  });
  return word;
}

__device__ __forceinline__ void support(const RangeWork& work, std::uint32_t* exact) {
  constexpr int kLanes = ops::kBallotLanes;
  constexpr int kRows = Strip::kWords / kLanes;
  auto first = work.first;
  const auto fetch = [&](auto& pack, std::uint64_t start) {
    static_for<kRows>([&](auto i) {
      pack[i] = ops::load_global_u32(work.plane + start + i * kLanes + work.lane);
    });
  };
  const auto emit = [&](const auto& pack, std::uint64_t start) {
    static_for<kRows>(
        [&](auto i) { exact[start + i * kLanes + work.lane] = transpose(pack[i], work.lane); });
  };
  if (first + Strip::kWords <= work.count) {
    std::uint32_t bits[kRows];
    fetch(bits, first);
    auto next = first + work.stride;
#pragma unroll 1
    for (; next + Strip::kWords <= work.count; next += work.stride) {
      std::uint32_t held[kRows];
      static_for<kRows>([&](auto i) { held[i] = bits[i]; });
      fetch(bits, next);
      emit(held, first);
      first = next;
    }
    emit(bits, first);
    first = next;
  }
  //: Only one strip is partial. Each live row still fills a whole warp.
  if (first < work.count) {
    auto held = ops::load_global_u32(work.plane + first + work.lane);
#pragma unroll 1
    for (; first + kLanes < work.count; first += kLanes) {
      const auto prior = held;
      held = ops::load_global_u32(work.plane + first + kLanes + work.lane);
      exact[first + work.lane] = transpose(prior, work.lane);
    }
    exact[first + work.lane] = transpose(held, work.lane);
  }
}

//: @region ranges
__device__ __forceinline__ void write_ranges(const Arguments& args, unsigned writer_first,
                                             unsigned writer_step, int plane, std::uint64_t first,
                                             std::uint64_t stride, int lane) {
  const auto& source = args.source;
  if (plane >= source.planes) return;
  const int slot = source.slots[plane];
  const int row = slot / plan::kCarryMaxLevels;
  const int level = slot % plan::kCarryMaxLevels;
  const auto& mask = source.masks[row][level];
  const auto words = mask.writer_words;
  if (first >= words) return;
  auto* exact = args.support[slot];
  const bool deposit = (row == source.read_terms) != args.reverse;
#pragma unroll 1
  for (unsigned writer = writer_first; writer < source.writers; writer += writer_step) {
    const auto& record = args.records[writer].geometry;
    const auto& traversal = deposit ? record.fold : record.read;
    const int extent = ops::warp_uniform(traversal.extent[level]);
    const auto offset = (std::uint64_t{writer} * source.token_words)
                        << ops::last_set(source.widths[level]);
    const RangeWork work{mask.words + offset, mask.output + offset, words, first, stride, lane};
    if (exact) support(work, exact + offset);
    if (extent > 1) {
      constexpr int kCases = 8;
      static_assert((1 << kCases) == Strip::kWords);
      uniform_switch<kCases>(ops::last_set(extent) - 1,
                             [&](auto index) { work.run<2 << decltype(index)::value>(); });
    }
  }
}

}  // namespace fsla::carry_backward_plan::blackwell
