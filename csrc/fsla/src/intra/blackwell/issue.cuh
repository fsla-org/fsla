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
  //: tensor memory's first column, read once: it is the launch's
  std::uint32_t base;

  __device__ __forceinline__ ops::TensorAddress column(int index) const {
    return ops::TensorAddress{base} + static_cast<unsigned>(index);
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

    //: a step's sixteen tokens are a fixed number of lines on from the step before: one descriptor, then adds
    constexpr unsigned kLines = Layout::kStepTokens * Layout::kLineBytes / S::kLineBytes;
    const ops::MatrixDescriptor first = S::lines(S::values(values.index));
    const ops::TensorAddress sums = column(Layout{Channels}.accumulator());
    const ops::TensorAddress weights = column(Layout{Channels}.weights(at.index & 1u));
#pragma unroll
    for (int step = 0; step < kSteps; ++step)
      ops::tensor_mma<0>(sums, weights + step * Layout::kStepColumns,
                         ops::MatrixDescriptor{first.value + step * kLines}, kStep, uint4{},
                         step > 0 || !at.first_of_block, lead, 1);

    commit(released(edges, set));
    commit(released(edges, stage));
    if (at.last_of_block) commit(ready(edges, Handoffs::kAccumulator));
    values.advance(args.fit.depth);
  }

  //: A step's write digits are a fixed number of lines on from the step before: one descriptor a level, then adds.
  static constexpr unsigned kStepLines = 2 * S::kBlock / S::kLineBytes;
  static constexpr auto kGram = ops::TensorInstruction::u8<Layout::kWriteTile>(Layout::kReadBlock);

  //: A level's Gram steps into its score tile: the resident slices' as one block, a swapped slice's one at a time.
  //: `stage` is its write stage's first line and `slice` its term's first slice; the rest is the launch's plan.
  __device__ __forceinline__ void gram(const LevelPlan& plan, unsigned stage, int slice,
                                       int resident, unsigned& pair, unsigned& swap) const {
    const int steps = static_cast<int>(plan.steps);
    const int from = slice + static_cast<int>(plan.before);
    const int left = resident - from;
    const int held = left < steps ? (left > 0 ? left : 0) : steps;
    //: a pair's two levels take the two score tiles, which change hands together
    const bool second = (plan.edges & LevelPlan::kSecond) != 0;
    const ops::TensorAddress scores = column(Layout{Channels}.score(second ? 1 : 0));
    const ops::TensorAddress slices = column(Layout{Channels}.slice(from));
    //: a 16-digit level's second K half is the zeroed block, a distance forward of its rows
    const unsigned line = stage + plan.lines;
    const unsigned leading = (plan.edges & LevelPlan::kNarrow)
                                 ? static_cast<unsigned>(S::zeros()) / S::kLineBytes - line
                                 : static_cast<unsigned>(S::kBlock / S::kLineBytes);
    const ops::MatrixDescriptor first =
        ops::MatrixDescriptor::mn<0>(line, leading, Layout::kLineBytes / S::kLineBytes);
    if (!second) {
      Turn{pair}.acquire(released(edges, Handoffs::kScore));
      ops::after_tensor_handoff();
    }

    //: every level is the widest's block, a step past its own or its resident slices off by its own test: steps
    //: under one shared test, or a block chosen by a switch, are branched around lane by lane
    constexpr int kMost = Layout::kMaxSteps;
#pragma unroll
    for (int step = 0; step < kMost; ++step)
      ops::tensor_gram(scores, slices + step * Layout::kSliceColumns,
                       ops::MatrixDescriptor{first.value + step * kStepLines}, kGram, step > 0,
                       lead, step < held);

#pragma unroll 1
    for (int step = held; step < steps; ++step, ++swap) {
      const unsigned slot = Handoffs::kSwap + (swap & 1u);
      const int place = Layout{Channels}.room() - Layout::kSwapSlots + static_cast<int>(swap & 1u);
      Turn{swap >> 1}.wait(ready(edges, slot));
      ops::after_tensor_handoff();
      ops::tensor_gram(scores, column(Layout{Channels}.slice(place)),
                       ops::MatrixDescriptor{first.value + step * kStepLines}, kGram, step > 0,
                       lead, true);
      commit(released(edges, slot));
    }
    if (plan.edges & LevelPlan::kEnds) {
      commit(ready(edges, Handoffs::kScore));
      ++pair;
    }
  }

  //: The Grams of a tile pair, then the value steps of the pair before it.
  __device__ __forceinline__ void run(const Walk& walk) const {
    const auto& fit = args.fit;
    const bool alone = fit.in_hand == 1;
    const int resident = fit.in_hand * fit.term_slices - fit.swapped;
    //: the write ring's first line, a stage's lines and its length, formed once
    const unsigned first = static_cast<unsigned>(S::write(fit, 0)) / S::kLineBytes;
    const unsigned lines = static_cast<unsigned>(fit.stage_bytes) / S::kLineBytes;
    const unsigned stages = static_cast<unsigned>(fit.depth * fit.pair_stages);
    const int levels = args.levels;
    unsigned pair = 0, swap = 0, group = 0;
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
#pragma unroll 1
      for (int term = 0; term < at.in_hand; ++term) {
        const bool leads = alone || term == 0, trails = alone || term == at.in_hand - 1;
#pragma unroll 1
        for (int l = 0; l < levels; ++l) {
          const LevelPlan plan = args.level[l];
          if ((plan.edges & LevelPlan::kOpens) && leads)
            Turn{write.lap}.wait(ready(edges, write.index));
          gram(plan, first + write.index * lines, slice, resident, pair, swap);
          if ((plan.edges & LevelPlan::kCloses) && trails) {
            commit(released(edges, write.index));
            write.advance(stages);
          }
        }
        slice += fit.term_slices;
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
