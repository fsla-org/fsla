// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A scale warp: the levels' scores in, a tile pair's weights out (docs/guides/blackwell/intra.md#a-scale-warps-order).
#pragma once

#include "intra/blackwell/walk.cuh"

namespace fsla::intra::blackwell {

struct Scale {
  Handoffs& edges;
  const Arguments& args;
  bool lead;

  __device__ __forceinline__ void run(const Walk& walk) const {
    const auto& fit = args.fit;
    unsigned level = 0;
    Ring values{};
    walk.each(fit, args.read_terms, [&](const Visit& at) {
#pragma unroll 1
      for (int n = 0; n < at.in_hand * args.levels; ++n, ++level) {
        const unsigned tile = Handoffs::kScore + (level & 1u);
        Turn{level >> 1}.wait(ready(edges, tile));
        arrive(released(edges, tile), lead);
      }
      //: the write factors ride the values stage
      Turn{values.lap}.wait(ready(edges, Handoffs::kValues + values.index));
      values.advance(fit.depth);

      const unsigned set = Handoffs::kWeights + (at.index & 1u);
      Turn{at.index >> 1}.acquire(released(edges, set));
      arrive(ready(edges, set), lead);
    });
    //: the CTA's last read block is drained by the scale warps too
    const unsigned blocks = walk.blocks();
    if (blocks) Turn{blocks - 1}.wait(ready(edges, Handoffs::kAccumulator));
  }
};

}  // namespace fsla::intra::blackwell
