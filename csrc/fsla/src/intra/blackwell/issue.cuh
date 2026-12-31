// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The issuing lane: every tensor step's order and every commit (docs/guides/blackwell/intra.md#the-issuers-order).
#pragma once

#include "common/atoms/mma.cuh"
#include "intra/blackwell/storage.cuh"
#include "intra/blackwell/walk.cuh"

namespace fsla::intra::blackwell {

template <class S, int Channels, int Depth, int Widest>
struct Issue {
  //: whether the arm's levels all have 16 digits, stepped once in BF16; else every step is of 32 bytes a side
  static constexpr bool kNarrow = Widest == Layout::kBlockDigits;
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
  __device__ __forceinline__ void value(const Visit& at, resource::Ring& values) const {
    constexpr auto kStep =
        ops::TensorInstruction::bf16<Channels + Layout::kMass>(Layout::kReadBlock);
    constexpr int kSteps = Layout::kValueSteps;
    using Weights = resource::Stages<S::layout().weight_sets()>;
    const unsigned set = Handoffs::kWeights + Weights::stage(at.index);
    const unsigned stage = Handoffs::kValues + values.stage();
    edges.credit[set].acquire(Weights::parity(at.index));
    if (at.first_of_block)
      edges.credit[Handoffs::kAccumulator].reserve(resource::Stages<1>::parity(at.block));
    ops::after_tensor_handoff();

    //: a step's sixteen tokens are a fixed number of lines on from the step before: one descriptor, then adds
    constexpr unsigned kLines = Layout::kStepTokens * Layout::kLineBytes / S::kLineBytes;
    const ops::MatrixDescriptor first = S::lines(S::values(values.stage()));
    const ops::TensorAddress sums = column(S::layout().accumulator());
    const ops::TensorAddress weights = column(S::layout().weights(Weights::stage(at.index)));
#pragma unroll
    for (int step = 0; step < kSteps; ++step)
      ops::tensor_mma<0>(sums, weights + step * Layout::kStepColumns,
                         ops::MatrixDescriptor{first.value + step * kLines}, kStep, uint4{},
                         step > 0 || !at.first_of_block, lead, 1);

    commit(edges.credit[set].free);
    commit(edges.credit[stage].free);
    if (at.last_of_block) commit(edges.credit[Handoffs::kAccumulator].ready);
    values.advance(args.fit.depth);
  }

  //: A K step advances by two 16-byte lines inside a panel. The next panel starts after all 64 rows.
  static constexpr int kPanelSteps = kPanelDigits / Layout::kSliceDigits;
  static constexpr unsigned kPanelLines = Layout::kWriteTile * kPanelDigits / S::kLineBytes;
  static constexpr unsigned kStepLines = Layout::kSliceDigits / S::kLineBytes;
  static constexpr auto kGram =
      kNarrow ? ops::TensorInstruction::bf16_rows<Layout::kWriteTile>(Layout::kReadBlock)
              : ops::TensorInstruction::u8<Layout::kWriteTile>(Layout::kReadBlock);

  //: A level's operands that no tile pair changes: its rows' descriptor word in the ring's first write stage and
  //: what a line on adds to it, its first slice's column in the term's and its steps.
  struct Rows {
    std::uint32_t word, slope, upper;
    int before, steps;
  };

  //: Among wider levels a 16-digit one's second K half is the zeroed block, a distance forward that shrinks as the
  //: rows move on.
  __device__ __forceinline__ Rows rows(int level, unsigned ring) const {
    const LevelPlan plan = args.level[level];
    const bool padded = !kNarrow && args.widths[level] == Layout::kBlockDigits;
    const unsigned line = ring + plan.lines;
    const unsigned leading = padded    ? static_cast<unsigned>(S::zeros()) / S::kLineBytes - line
                             : kNarrow ? static_cast<unsigned>(S::kBlock / S::kLineBytes)
                                       : 1u;
    const auto first = ops::MatrixDescriptor::k_planes(line, leading);
    return {static_cast<std::uint32_t>(first.value), padded ? 1u - (1u << 16) : 1u, plan.upper,
            static_cast<int>(plan.before), static_cast<int>(plan.steps)};
  }

  //: One Gram step, off where it is not `live`.
  __device__ __forceinline__ void score(ops::TensorAddress scores, ops::TensorAddress slice,
                                        std::uint32_t word, std::uint32_t upper, int step,
                                        bool live) const {
    const unsigned advance = step / kPanelSteps * kPanelLines + step % kPanelSteps * kStepLines;
    const ops::MatrixDescriptor write{(std::uint64_t{upper} << 32) | (word + advance)};
    if constexpr (kNarrow)
      ops::tensor_mma<0>(scores, slice, write, kGram, uint4{}, false, lead, live);
    else
      ops::tensor_gram(scores, slice, write, kGram, step > 0, lead, live);
  }

  //: A level's Gram steps into its score tile: the resident slices' as one block, a swapped slice's one at a time.
  //: `word` is its rows' in its write stage, `slice` its first slice.
  template <bool kSwaps>
  __device__ __forceinline__ void gram(const Rows& level, int tile, std::uint32_t word, int slice,
                                       int resident, unsigned& swap) const {
    const ops::TensorAddress scores = column(S::layout().score(tile));
    const ops::TensorAddress slices = column(S::layout().slice(slice));
    int held = level.steps;
    if constexpr (kSwaps) {
      const int left = resident - slice;
      held = left < held ? (left > 0 ? left : 0) : held;
    }

    //: every level is the call's widest's block, a step past its own or its resident slices off by its own test:
    //: steps under one shared test, or a block chosen by a switch here, are branched around lane by lane
    constexpr int kMost = level_steps(Widest);
#pragma unroll
    for (int step = 0; step < kMost; ++step)
      score(scores, slices + step * Layout::kSliceColumns, word, level.upper, step,
            (kMost == 1 && !kSwaps) || step < held);

    if constexpr (kSwaps) {
#pragma unroll 1
      for (int step = held; step < level.steps; ++step, ++swap) {
        const unsigned stage = SwapStages::stage(swap);
        const unsigned slot = Handoffs::kSwap + stage;
        const int place = S::layout().room() - Layout::kSwapSlots + static_cast<int>(stage);
        edges.credit[slot].acquire(SwapStages::parity(swap));
        ops::after_tensor_handoff();
        score(scores, column(S::layout().slice(place)), word, level.upper, step, true);
        commit(edges.credit[slot].free);
      }
    }
  }

  //: What the Grams count over the CTA: the write ring's place, the pairs of levels and the swapped slices.
  struct Count {
    resource::Ring write;
    unsigned pair, swap, stages, lines;
  };

  __device__ __forceinline__ void open(const Count& at) const {
    //: the stage's copies landed or, where the arm widens them, its rows widened
    edges.credit[(kNarrow ? Handoffs::kWidened : 0) + at.write.stage()].acquire(at.write.parity());
  }

  __device__ __forceinline__ void close(Count& at) const {
    commit(edges.credit[at.write.stage()].free);
    at.write.advance(at.stages);
  }

  //: A term's levels: its first opens the tile's write stage and its last closes it, and with one term in hand
  //: each pair of levels has a stage of its own. A pair's two levels take the two score tiles, which change
  //: hands together; of two sets of tiles a term's pairs, or its one pair and the next term's, take each in turn.
  template <bool kSwaps>
  __device__ __forceinline__ void term(const Rows (&level)[Depth], Count& at, int slice,
                                       int resident, bool leads, bool trails, bool alone) const {
    static_for<Depth>([&](auto index) {
      constexpr int l = decltype(index)::value;
      constexpr bool kSecond = l % 2 == 1, kLast = l == Depth - 1;
      if constexpr (l == 0) {
        if (leads) open(at);
      } else if constexpr (!kSecond) {
        if (alone) open(at);
      }
      using Scores = resource::Stages<S::layout().score_sets()>;
      const unsigned set = Depth > 2 ? Scores::stage(l / 2) : Scores::stage(at.pair);
      if constexpr (!kSecond) {
        edges.credit[Handoffs::kScore + set].reserve(Scores::parity(at.pair));
        ops::after_tensor_handoff();
      }
      gram<kSwaps>(level[l], Layout::kScoreTiles * set + (kSecond ? 1 : 0),
                   level[l].word + at.write.stage() * at.lines * level[l].slope,
                   slice + level[l].before, resident, at.swap);
      if constexpr (kSecond || kLast) {
        commit(edges.credit[Handoffs::kScore + set].ready);
        ++at.pair;
      }
      if constexpr (kLast) {
        if (trails) close(at);
      } else if constexpr (kSecond) {
        if (alone) close(at);
      }
    });
  }

  //: The Grams of a tile pair, then the value steps of the pair before it.
  __device__ __forceinline__ void run(const Walk& walk) const {
    const auto& fit = args.fit;
    const bool alone = fit.in_hand == 1;
    const int resident = fit.in_hand * fit.term_slices - fit.swapped;
    const unsigned ring = static_cast<unsigned>(S::write(fit, 0)) / S::kLineBytes;

    Rows level[Depth];
    static_for<Depth>([&](auto index) {
      constexpr int l = decltype(index)::value;
      level[l] = rows(l, ring);
    });
    Count count{{},
                0,
                0,
                static_cast<unsigned>(fit.depth * fit.pair_stages),
                static_cast<unsigned>(fit.stage_bytes) / S::kLineBytes};

    unsigned group = 0;
    resource::Ring values{};
    Visit before{};
    walk.each(fit, args.read_terms, [&](const Visit& at) {
      if (at.first_of_group) {
        edges.credit[Handoffs::kSlices].acquire(resource::Stages<1>::parity(group));
        ops::after_tensor_handoff();
      }
      int slice = 0;
#pragma unroll 1
      for (int n = 0; n < at.in_hand; ++n) {
        const bool leads = n == 0, trails = n == at.in_hand - 1;
        //: only a term with a slice past the resident ones pays for swapping
        if (slice + fit.term_slices <= resident)
          term<false>(level, count, slice, resident, leads, trails, alone);
        else
          term<true>(level, count, slice, resident, leads, trails, alone);
        slice += fit.term_slices;
      }
      if (at.last_of_group) {
        commit(edges.credit[Handoffs::kSlices].free);
        ++group;
      }
      if (at.index) value(before, values);
      before = at;
    });
    if (walk.blocks()) value(before, values);
  }
};

}  // namespace fsla::intra::blackwell
