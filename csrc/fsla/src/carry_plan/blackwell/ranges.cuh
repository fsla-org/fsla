// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Disjoint strips of the token-packed masks (docs/guides/blackwell/carry.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "carry_plan/blackwell/launch.cuh"
#include "common/carry/ranges.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"
#include "common/structure_switch.cuh"

namespace fsla::carry_plan::blackwell {

//: @region ranges
using carry::planning::RangeWork;
using carry::planning::Strip;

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
