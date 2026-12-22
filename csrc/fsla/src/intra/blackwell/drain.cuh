// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A drain warp: the read slices in, a read block's sums out (docs/guides/blackwell/intra.md#a-drain-warps-order).
#pragma once

#include "common/atoms/copy.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/reduce.cuh"
#include "common/atoms/tensor.cuh"
#include "common/static_for.cuh"
#include "common/structure_switch.cuh"
#include "intra/blackwell/storage.cuh"
#include "intra/blackwell/walk.cuh"

namespace fsla::intra::blackwell {

//: A warp holds its lane quarter's 32 read tokens: a lane brings its token's digits and reduces its token's row.
template <class S, int Channels, int Depth, int Widest>
struct Drain {
  static constexpr int kGroups = Channels / 4;
  //: FIXED by the contract: the value width is whole 8-channel pieces, two reductions each
  static constexpr int kPieceGroups = 2;
  //: the value widths one stored width serves: its last 32 channels hold one to four pieces
  static constexpr int kWidths = ops::kBallotLanes / (4 * kPieceGroups);
  static constexpr int kLoads = Channels / ops::kBallotLanes;
  //: the batch being stored and the batch loaded behind it take half the row's registers
  static constexpr int kBatch = Channels / (4 * Layout::kSliceColumns);

  Handoffs& edges;
  const Arguments& args;
  const Walk& walk;
  //: the thread's lane of tensor memory, which is its read token's place in the block
  unsigned lane;
  bool lead;
  //: tensor memory's first column, read once: it is the launch's
  std::uint32_t base;

  //: A read block's row of sums, where it goes and whether its token is one of the window's.
  struct Row {
    float sums[Channels];
    float* out;
    bool live;
  };

  //: A place in a group's slices, in the issuer's order, with its level's width.
  struct Cursor {
    int term, level, step, slice, width;
  };

  //: Every level's read rows and width, read once: a slice's address never waits on an argument's load.
  struct Levels {
    const std::uint8_t *rows0, *rows1, *rows2, *rows3;
    int width0, width1, width2, width3;

    __device__ __forceinline__ const std::uint8_t* rows(int level) const {
      return level == 0 ? rows0 : (level == 1 ? rows1 : (level == 2 ? rows2 : rows3));
    }

    __device__ __forceinline__ int width(int level) const {
      return level == 0 ? width0 : (level == 1 ? width1 : (level == 2 ? width2 : width3));
    }
  };

  //: A slice in registers: its place in the group, none below zero, whether its level has a second digit block,
  //: and the two blocks' words as loaded.
  struct Slot {
    int slice;
    bool wide;
    std::uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
  };

  //: A batch of slots with no array among them, so each word is a register.
  template <int N, class = void>
  struct Slots {
    Slot head;
    Slots<N - 1> tail;
  };

  template <class Void>
  struct Slots<0, Void> {};

  using Batch = Slots<kBatch>;

  __device__ __forceinline__ ops::TensorAddress column(int index) const {
    return own_column(base, lane, static_cast<unsigned>(index));
  }

  //: A read token's place in its block and on the call's axis; past the window's tokens it reads a tile back.
  __device__ __forceinline__ int token(int read) const {
    return read * Layout::kReadBlock + static_cast<int>(lane);
  }

  __device__ __forceinline__ int row(int read) const {
    const int at = token(read);
    return walk.token + (at < walk.held ? at : at - Layout::kWriteTile);
  }

  //: A level the call lacks repeats its last: selected, never indexed at run time.
  __device__ __forceinline__ Levels levels() const {
    constexpr int last = Depth - 1;
    return {args.read[0],
            args.read[last < 1 ? last : 1],
            args.read[last < 2 ? last : 2],
            args.read[last],
            args.widths[0],
            args.widths[last < 1 ? last : 1],
            args.widths[last < 2 ? last : 2],
            args.widths[last]};
  }

  __device__ __forceinline__ void advance(Cursor& at, const Levels& all) const {
    ++at.slice;
    if (++at.step < level_steps(at.width)) return;
    at.step = 0;
    if (++at.level == Depth) {
      at.level = 0;
      ++at.term;
    }
    at.width = all.width(at.level);
  }

  //: A slice's two digit blocks of the lane's token; a 16-digit level has the first alone.
  __device__ __forceinline__ void lines(Slot& slot, const Cursor& at, const Levels& all,
                                        unsigned plane, int line) const {
    const bool wide = at.width > Layout::kBlockDigits;
    const unsigned blocks = at.width / Layout::kBlockDigits;
    const unsigned tile =
        (plane + at.term) * (args.tokens / Layout::kWriteTile) + line / Layout::kWriteTile;
    const unsigned block = tile * blocks + 2 * at.step;
    const std::uint8_t* const first = all.rows(at.level) + std::uint64_t{block} * S::kBlock
                                      + line % Layout::kWriteTile * S::kLineBytes;
    const uint4 low = ops::load_vec16(first);
    const uint4 high =
        Widest > Layout::kBlockDigits ? ops::load_vec16(wide ? first + S::kBlock : first) : uint4{};
    //: the block's bytes are made digits at the store: a batch's loads are issued with no use between them
    slot.wide = wide;
    slot.w0 = low.x, slot.w1 = low.y, slot.w2 = low.z, slot.w3 = low.w;
    slot.w4 = high.x, slot.w5 = high.y, slot.w6 = high.z, slot.w7 = high.w;
  }

  template <int N>
  __device__ __forceinline__ void load(Slots<N>& batch, Cursor& at, const Levels& all, int terms,
                                       int past, unsigned plane, int line) const {
    if constexpr (N > 0) {
      //: past the last slice a slot is empty and zero: every word is defined on every path, or it leaves registers
      if (at.term < terms && at.slice < past) {
        lines(batch.head, at, all, plane, line);
        batch.head.slice = at.slice;
        advance(at, all);
      } else {
        batch.head = Slot{-1, false, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      }
      load(batch.tail, at, all, terms, past, plane, line);
    }
  }

  template <int N, class Place>
  __device__ __forceinline__ void store(const Slots<N>& batch, Place& place) const {
    if constexpr (N > 0) {
      if (batch.head.slice >= 0) place(batch.head);
      store(batch.tail, place);
    }
  }

  //: No slice in any slot, every word defined.
  template <int N>
  __device__ __forceinline__ void clear(Slots<N>& batch) const {
    if constexpr (N > 0) {
      batch.head = Slot{-1, false, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      clear(batch.tail);
    }
  }

  //: The next group's rows asked into the L2 as a group starts, so its slices' loads find them near: a level's rows of
  //: a read block's tiles are one run, and one thread asks for it.
  __device__ __forceinline__ void ask(const Following& to) const {
    const unsigned tiles = args.tokens / Layout::kWriteTile;
    const unsigned plane = (walk.batch * args.heads + walk.head) * args.read_terms + to.term;
    const int first = to.read * Layout::kReadBlock;
    const int held =
        walk.held - first < Layout::kReadBlock ? Layout::kWriteTile : Layout::kReadBlock;
    const Levels all = levels();
#pragma unroll 1
    for (int term = 0; term < to.in_hand; ++term) {
      static_for<Depth>([&](auto index) {
        constexpr int l = decltype(index)::value;
        const unsigned tile = (plane + term) * tiles + (walk.token + first) / Layout::kWriteTile;
        const unsigned bytes = all.width(l) * Layout::kWriteTile;
        ops::prefetch_l2(all.rows(l) + std::uint64_t{tile} * bytes,
                         {static_cast<unsigned>(all.width(l) * held)}, lane == 0);
      });
    }
  }

  //: The first batch of the group a tile pair hands over to, loaded while that pair still computes.
  __device__ __forceinline__ void bring(Batch& held, const Following& to) const {
    const unsigned plane = (walk.batch * args.heads + walk.head) * args.read_terms + to.term;
    const Levels all = levels();
    Cursor first{0, 0, 0, 0, all.width0};
    load(held, first, all, to.in_hand, to.in_hand * args.fit.term_slices, plane, row(to.read));
  }

  //: The group's slices from `from` to `past`: a trip loads a batch and stores the batch the trip before loaded.
  //: `held` is the group's first batch where the tile pair before brought it, and is left empty.
  template <class Place>
  __device__ __forceinline__ void feed(const Visit& at, int from, int past, Batch& held,
                                       Place place) const {
    const bool brought = held.head.slice >= 0;
    if (from >= past) return;
    const unsigned plane = (walk.batch * args.heads + walk.head) * args.read_terms + at.term;
    const int line = row(at.read);
    const Levels all = levels();
    Cursor next{0, 0, 0, 0, all.width0};
    //: the slices past the resident ones start where the launch found: no tile pair walks the group to them
    if (from > 0) {
      const SlicePlace& first = args.swapped;
      next = {first.term, first.level, first.step, from, all.width(first.level)};
    }
#pragma unroll 1
    while (brought && next.slice < kBatch && next.slice < past) advance(next, all);
    if (!brought) load(held, next, all, at.in_hand, past, plane, line);
#pragma unroll 1
    while (held.head.slice >= 0) {
      Batch fresh;
      load(fresh, next, all, at.in_hand, past, plane, line);
      store(held, place);
      held = fresh;
    }
  }

  __device__ __forceinline__ void announce() const {
    ops::tensor_writes_done();
    ops::before_tensor_handoff();
    arrive(ready(edges, Handoffs::kSlices), lead);
  }

  //: A slice's 32 bytes a lane of tensor memory: its two digit blocks, a 16-digit level's second zero, or, in an arm
  //: whose every level has 16 digits, its one block widened to BF16.
  __device__ __forceinline__ static ops::TensorWords8 digits(const Slot& in) {
    if constexpr (Widest == Layout::kBlockDigits) {
      const uint2 a = ops::scaled_byte_pairs(in.w0), b = ops::scaled_byte_pairs(in.w1);
      const uint2 c = ops::scaled_byte_pairs(in.w2), d = ops::scaled_byte_pairs(in.w3);
      return {{a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y}};
    } else {
      return {{in.w0, in.w1, in.w2, in.w3, in.wide ? in.w4 : 0u, in.wide ? in.w5 : 0u,
               in.wide ? in.w6 : 0u, in.wide ? in.w7 : 0u}};
    }
  }

  //: Where a loaded slice goes. Force-inlined at every store: a call would pass the slot through memory.
  struct Place {
    const Drain& drain;
    int resident;
    bool& told;
    unsigned& swap;

    __device__ __forceinline__ void operator()(const Slot& in) const {
      const ops::TensorWords8 words = digits(in);
      if (in.slice < resident) {
        ops::write_tensor_words(drain.column(S::layout().slice(in.slice)), words);
        return;
      }
      //: the issuer starts the group's Grams on its resident slices, and they free the slots
      if (!told) drain.announce();
      told = true;
      const unsigned slot = Handoffs::kSwap + (swap & 1u);
      const int place = S::layout().room() - Layout::kSwapSlots + static_cast<int>(swap & 1u);
      Turn{swap >> 1}.acquire(released(drain.edges, slot));
      ops::after_tensor_handoff();
      ops::write_tensor_words(drain.column(S::layout().slice(place)), words);
      ops::tensor_writes_done();
      ops::before_tensor_handoff();
      arrive(ready(drain.edges, slot), drain.lead);
      ++swap;
    }
  };

  //: A visit's slices: the group's resident ones at its first tile pair, the swapped ones at each.
  //: A group's last tile pair then brings the next group's first batch, unless the walk's pass ends there.
  __device__ __forceinline__ void serve(const Visit& at, unsigned& group, unsigned& swap,
                                        Batch& held, bool ends) const {
    const auto& fit = args.fit;
    const int resident = fit.in_hand * fit.term_slices - fit.swapped;
    if (at.first_of_group) {
      Turn{group}.acquire(released(edges, Handoffs::kSlices));
      ops::after_tensor_handoff();
    }
    bool told = !at.first_of_group;
    feed(at, at.first_of_group ? 0 : resident, at.in_hand * fit.term_slices, held,
         Place{*this, resident, told, swap});
    if (!told) announce();
    if (at.first_of_group) {
      Visit last = at;
      last.last_of_group = true;
      const Following next = walk.following(fit, args.read_terms, last);
      if (next.any) ask(next);
    }
    group += at.first_of_group;
    const Following to = walk.following(fit, args.read_terms, at);
    if (to.any && !ends) bring(held, to);
  }

  //: The mass is loaded and reduced first, which frees its registers; then the row, and the accumulator.
  __device__ __forceinline__ void accumulator(unsigned block, int read, Row& held) const {
    const int base = S::layout().accumulator();
    const int plane = walk.batch * args.heads + walk.head;
    const int at = plane * args.tokens + row(read);
    held.live = token(read) < walk.held;
    held.out =
        args.num + std::uint64_t{static_cast<unsigned>(at)} * static_cast<unsigned>(args.channels);
    Turn{block}.wait(ready(edges, Handoffs::kAccumulator));
    ops::after_tensor_handoff();
    const auto mass = ops::read_tensor_octet(column(base + Channels));
    ops::tensor_reads_done();
    ops::red_global_add_f32(args.den + at, held.live ? mass.values[0] : 0.f);

    //: every load of the row is issued, then one wait, then the accumulator is given back
    ops::TensorWords32 part[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i)
      part[i] = ops::read_tensor_words(column(base + i * ops::kBallotLanes));
    ops::tensor_reads_done();
    ops::before_tensor_handoff();
    arrive(released(edges, Handoffs::kAccumulator), lead);
    //: a lane past the window's tokens holds zeros: its adds change nothing
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      static_for<ops::kBallotLanes>([&](auto index) {
        constexpr int j = decltype(index)::value;
        held.sums[i * ops::kBallotLanes + j] = held.live ? __uint_as_float(part[i].values[j]) : 0.f;
      });
    }
  }

  //: One four-wide reduction at its group's fixed place in the row.
  template <int Group>
  __device__ __forceinline__ void reduce(const Row& held) const {
    ops::red_global_add_v4_f32(held.out + 4 * Group, held.sums[4 * Group], held.sums[4 * Group + 1],
                               held.sums[4 * Group + 2], held.sums[4 * Group + 3]);
  }

  //: The reductions the call's value width holds: a channel group past it is never added.
  __device__ __forceinline__ int live_groups() const { return args.channels >> 2; }

  //: A row's reductions as one straight block, its length picked by the pieces the stored width's last 32 lack.
  __device__ __forceinline__ void flush(const Row& held) const {
    uniform_switch<kWidths>((kGroups - live_groups()) >> 1, [&](auto lacking) {
      constexpr int kLive = kGroups - kPieceGroups * decltype(lacking)::value;
      static_for<kLive>([&](auto index) { reduce<decltype(index)::value>(held); });
    });
  }

  //: A row and the slice loop's state are never live together: the first block's row is loaded between two passes
  //: of the walk, reduced a pace apart where the later block brings no further slice, and at once otherwise.
  __device__ __forceinline__ void run() const {
    //: the nanoseconds between two spaced reductions, about a tile pair (docs/specs/kernels/intra/blackwell.md)
    constexpr std::uint32_t kPace = 1000;
    const auto& fit = args.fit;
    const unsigned turn = fit.groups * walk.tiles[0];
    const unsigned blocks = walk.blocks();
    const bool quiet = fit.swapped == 0 && fit.groups == 1;
    unsigned group = 0, swap = 0;
    //: through the later block's first tile pair: its slices are brought before the first block's row is loaded
    {
      Batch held;
      clear(held);
      walk.each(fit, args.read_terms, [&](const Visit& at) {
        if (at.index <= turn) serve(at, group, swap, held, at.index == turn);
      });
    }
    if (blocks == 0) return;

    if (!quiet && blocks > 1) {
      Row first;
      accumulator(0, walk.sooner, first);
      flush(first);
      Batch held;
      clear(held);
      walk.each(fit, args.read_terms, [&](const Visit& at) {
        if (at.index > turn) serve(at, group, swap, held, false);
      });
    }
    if (quiet && blocks > 1) {
      Row first;
      accumulator(0, walk.sooner, first);
      //: one reduction, then a pace asleep, until the later block's last value group has committed
      const ops::SmemAddr ended = ops::smem_addr(&ready(edges, Handoffs::kAccumulator));
      const int live = live_groups();
      int next = 0;
#pragma unroll 1
      for (; next < live; ++next) {
        if (ops::lane_all(ops::mbar_test(ended, Turn{1}.phase()))) break;
        uniform_switch<kGroups>(next, [&](auto at) { reduce<decltype(at)::value>(first); });
        ops::sleep_for(kPace);
      }
      //: what the later block's end overtook: issued here, one a trip
#pragma unroll 1
      for (; next < live; ++next)
        uniform_switch<kGroups>(next, [&](auto at) { reduce<decltype(at)::value>(first); });
    }
    Row last;
    accumulator(blocks - 1, blocks > 1 ? walk.later : walk.sooner, last);
    flush(last);
  }
};

}  // namespace fsla::intra::blackwell
