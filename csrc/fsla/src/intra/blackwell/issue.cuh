// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The issuing lane: every tensor step's order and every commit (docs/guides/blackwell/intra.md#the-issuers-order).
#pragma once

#include "common/atoms/mma.cuh"
#include "intra/blackwell/storage.cuh"
#include "intra/blackwell/walk.cuh"

namespace fsla::intra::blackwell {

template <class S, int Channels>
struct Issue {
  Handoffs& edges;
  const Arguments& args;
  bool lead;

  __device__ __forceinline__ ops::TensorAddress column(int index) const {
    return ops::TensorAddress{edges.tensor_base} + static_cast<unsigned>(index);
  }

  __device__ __forceinline__ void commit(Signal& signal) const {
    ops::commit_tensor(ops::smem_addr(&signal), lead);
  }

  //: A tile pair's four value steps into the read block's accumulator, the block's first overwriting it.
  __device__ __forceinline__ void value(const Visit& at, Ring& values) const {
    constexpr auto kStep =
        ops::TensorInstruction::bf16<Channels + Layout::kMass>(Layout::kReadBlock);
    constexpr int kSteps = Layout::kValueSteps;
    const unsigned set = Handoffs::kWeights + (at.index & 1u);
    const unsigned stage = Handoffs::kValues + values.index;
    Turn{at.index >> 1}.wait(ready(edges, set));
    Turn{values.lap}.wait(ready(edges, stage));
    if (at.first_of_block) Turn{at.block}.acquire(released(edges, Handoffs::kAccumulator));
    ops::after_tensor_handoff();

    const ops::SmemAddr rows = S::values(values.index);
    const ops::TensorAddress sums = column(Layout{Channels}.accumulator());
    const ops::TensorAddress weights = column(Layout{Channels}.weights(at.index & 1u));
#pragma unroll
    for (int step = 0; step < kSteps; ++step)
      ops::tensor_mma<0>(sums, weights + step * Layout::kStepColumns,
                         S::lines(rows + step * Layout::kStepTokens * Layout::kLineBytes), kStep,
                         uint4{}, step > 0 || !at.first_of_block, lead, 1);

    commit(released(edges, set));
    commit(released(edges, stage));
    if (at.last_of_block) commit(ready(edges, Handoffs::kAccumulator));
    values.advance(args.fit.depth);
  }

  //: A level's Gram steps into its score tile: the resident slices' as one block, a swapped slice's one at a time.
  __device__ __forceinline__ void gram(ops::SmemAddr rows, int width, int& slice, int resident,
                                       unsigned& level, unsigned& swap) const {
    constexpr auto kStep = ops::TensorInstruction::u8<Layout::kWriteTile>(Layout::kReadBlock);
    constexpr int kMost = Layout::kMaxSteps;
    const int steps = level_steps(width);
    const int left = resident - slice;
    const int held = left < steps ? (left > 0 ? left : 0) : steps;
    const unsigned tile = Handoffs::kScore + (level & 1u);
    const ops::TensorAddress scores = column(Layout{Channels}.score(level & 1u));
    const unsigned leading = width > Layout::kBlockDigits ? S::kBlock : S::zeros() - rows;
    Turn{level >> 1}.acquire(released(edges, tile));
    ops::after_tensor_handoff();

#pragma unroll
    for (int step = 0; step < kMost; ++step)
      ops::tensor_gram(scores, column(Layout{Channels}.slice(slice + step)),
                       S::digits(rows + step * 2 * S::kBlock, leading), kStep, step > 0, lead,
                       step < held);

#pragma unroll 1
    for (int step = held; step < steps; ++step, ++swap) {
      const unsigned slot = Handoffs::kSwap + (swap & 1u);
      const int place = Layout{Channels}.room() - Layout::kSwapSlots + static_cast<int>(swap & 1u);
      Turn{swap >> 1}.wait(ready(edges, slot));
      ops::after_tensor_handoff();
      ops::tensor_gram(scores, column(Layout{Channels}.slice(place)),
                       S::digits(rows + step * 2 * S::kBlock, leading), kStep, step > 0, lead,
                       true);
      commit(released(edges, slot));
    }
    slice += steps;
    commit(ready(edges, tile));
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
      //: the drain warps' tick, a tile pair
      const unsigned tick = Handoffs::kPace + (at.index & 1u);
      Turn{at.index >> 1}.acquire(released(edges, tick));
      arrive(ready(edges, tick), lead);
      if (at.first_of_group) {
        Turn{group}.wait(ready(edges, Handoffs::kSlices));
        ops::after_tensor_handoff();
      }
      int slice = 0;
      ops::SmemAddr rows = 0;
#pragma unroll 1
      for (int term = 0; term < at.in_hand; ++term) {
#pragma unroll 1
        for (int l = 0; l < args.levels; ++l) {
          const bool end = l == args.levels - 1;
          const bool opens = alone ? l % 2 == 0 : l == 0;
          const bool closes = alone ? (l % 2 == 1 || end) : (term == at.in_hand - 1 && end);
          if (opens) rows = S::write(fit, write.index);
          if (opens && (alone || term == 0)) Turn{write.lap}.wait(ready(edges, write.index));
          gram(rows, args.widths[l], slice, resident, level, swap);
          rows += args.widths[l] * Layout::kWriteTile;

          if (closes) {
            commit(released(edges, write.index));
            write.advance(fit.depth * fit.pair_stages);
          }
        }
      }
      if (at.last_of_group) {
        commit(released(edges, Handoffs::kSlices));
        ++group;
      }
      if (at.index) value(before, values);
      before = at;
    });
    if (walk.blocks()) value(before, values);
  }
};

}  // namespace fsla::intra::blackwell
