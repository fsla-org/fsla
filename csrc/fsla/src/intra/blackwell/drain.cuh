// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A drain warp: the read slices in, a read block's sums out (docs/guides/blackwell/intra.md#a-drain-warps-order).
#pragma once

#include "intra/blackwell/walk.cuh"

namespace fsla::intra::blackwell {

struct Drain {
  Handoffs& edges;
  const Arguments& args;
  bool lead;

  __device__ __forceinline__ void accumulator(unsigned block) const {
    Turn{block}.wait(ready(edges, Handoffs::kAccumulator));
    arrive(released(edges, Handoffs::kAccumulator), lead);
  }

  //: A block's sums are loaded only after the next block's first tile pair has its slices.
  __device__ __forceinline__ void run(const Walk& walk) const {
    const auto& fit = args.fit;
    const int resident = fit.in_hand * fit.term_slices - fit.swapped;
    unsigned group = 0, swap = 0;
    walk.each(fit, args.read_terms, [&](const Visit& at) {
      if (at.first_of_group) {
        Turn{group}.acquire(released(edges, Handoffs::kSlices));
        arrive(ready(edges, Handoffs::kSlices), lead);
        ++group;
      }
#pragma unroll 1
      for (int slice = resident; slice < at.in_hand * fit.term_slices; ++slice, ++swap) {
        const unsigned slot = Handoffs::kSwap + (swap & 1u);
        Turn{swap >> 1}.acquire(released(edges, slot));
        arrive(ready(edges, slot), lead);
      }
      if (at.first_of_block && at.block) accumulator(at.block - 1);
    });
    const unsigned blocks = walk.blocks();
    if (blocks) accumulator(blocks - 1);
  }
};

}  // namespace fsla::intra::blackwell
