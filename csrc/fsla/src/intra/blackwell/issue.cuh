// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The issuing lane: every tensor step's order and every commit (docs/guides/blackwell/intra.md#the-issuers-order).
#pragma once

#include "intra/blackwell/walk.cuh"

namespace fsla::intra::blackwell {

struct Issue {
  Handoffs& edges;
  const Arguments& args;
  bool lead;

  //: A tile pair's value steps: its weights and values in, their releases and a read block's hand-over out.
  __device__ __forceinline__ void value(const Visit& at, Ring& values) const {
    const unsigned set = Handoffs::kWeights + (at.index & 1u);
    const unsigned stage = Handoffs::kValues + values.index;
    Turn{at.index >> 1}.wait(ready(edges, set));
    Turn{values.lap}.wait(ready(edges, stage));
    if (at.first_of_block) Turn{at.block}.acquire(released(edges, Handoffs::kAccumulator));

    arrive(released(edges, set), lead);
    arrive(released(edges, stage), lead);
    if (at.last_of_block) arrive(ready(edges, Handoffs::kAccumulator), lead);
    values.advance(args.fit.depth);
  }

  //: A level's Gram steps into its score tile: a swapped slice's slot in and back, then the level's commit.
  __device__ __forceinline__ void gram(int steps, int& slice, int resident, unsigned& level,
                                       unsigned& swap) const {
    const unsigned tile = Handoffs::kScore + (level & 1u);
#pragma unroll 1
    for (int step = 0; step < steps; ++step, ++slice) {
      const unsigned slot = Handoffs::kSwap + (swap & 1u);
      if (slice >= resident) Turn{swap >> 1}.wait(ready(edges, slot));
      if (step == 0) Turn{level >> 1}.acquire(released(edges, tile));

      if (slice >= resident) {
        arrive(released(edges, slot), lead);
        ++swap;
      }
    }
    arrive(ready(edges, tile), lead);
    ++level;
  }

  //: The Grams of a tile pair, then the value steps of the pair before it.
  __device__ __forceinline__ void run(const Walk& walk) const {
    const auto& fit = args.fit;
    const bool alone = fit.in_hand == 1;
    const int resident = fit.in_hand * fit.term_slices - fit.swapped;
    unsigned level = 0, swap = 0, group = 0;
    Ring write{}, values{};
    Visit before{};
    walk.each(fit, args.read_terms, [&](const Visit& at) {
      if (at.first_of_group) Turn{group}.wait(ready(edges, Handoffs::kSlices));
      int slice = 0;
#pragma unroll 1
      for (int term = 0; term < at.in_hand; ++term) {
#pragma unroll 1
        for (int l = 0; l < args.levels; ++l) {
          const bool end = l == args.levels - 1;
          const bool opens = alone ? l % 2 == 0 : (term == 0 && l == 0);
          const bool closes = alone ? (l % 2 == 1 || end) : (term == at.in_hand - 1 && end);
          if (opens) Turn{write.lap}.wait(ready(edges, write.index));
          gram(level_steps(args.widths[l]), slice, resident, level, swap);

          if (closes) {
            arrive(released(edges, write.index), lead);
            write.advance(fit.depth * fit.pair_stages);
          }
        }
      }
      if (at.last_of_group) {
        arrive(released(edges, Handoffs::kSlices), lead);
        ++group;
      }
      if (at.index) value(before, values);
      before = at;
    });
    if (walk.blocks()) value(before, values);
  }
};

}  // namespace fsla::intra::blackwell
