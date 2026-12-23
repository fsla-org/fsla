// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A visit's token turned into its tables: each set's live digits, each digit's sets, the visit's share of each set's pieces
// (docs/specs/kernels/decode/blackwell.md#a-visit).
#pragma once

#include <cuda_runtime.h>

#include <cuda/std/bit>

#include <cstdint>
#include <type_traits>

#include "common/atoms/address.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/reduce.cuh"
#include "common/atoms/warp.cuh"
#include "common/stamp_rows.cuh"
#include "common/static_for.cuh"
#include "decode/blackwell/launch.cuh"
#include "decode/stamps.h"

namespace fsla::decode::blackwell {

//: A CTA's stretch of the heads' line, taken a visit at a time: the fractions [from, to) of `ctas` of one head.
struct Stretch {
  unsigned head, from, left;

  __device__ __forceinline__ static Stretch of(const Arguments& args, unsigned block) {
    const unsigned rest = block * args.remainder;
    const unsigned low = __umulhi(rest, args.reciprocal);
    const unsigned from = rest - low * args.ctas;
    const bool over = from >= args.ctas;
    return {block * args.quotient + low + (over ? 1u : 0u), over ? from - args.ctas : from,
            args.heads};
  }

  __device__ __forceinline__ unsigned to(const Arguments& args) const {
    const unsigned end = from + left;
    return end < args.ctas ? end : args.ctas;
  }

  __device__ __forceinline__ Stretch next(const Arguments& args) const {
    return {head + 1u, 0u, left - (to(args) - from)};
  }
};

//: @region lists
template <int Channels, int Depth, int Stamp>
struct Lists {
  using Cursor = warpline::Cursor<stamps::kCapacity>;

  //: FIXED by the spec: a lane holds eight channels of one leaf, so a warp's piece is 256 leaf-channels.
  static constexpr int kPieceBits = Channels == plan::kDecodeWidths[0] ? 3 : 2;
  //: A mask word holds one bit per byte of the chunk above the count of earlier live digits.
  static constexpr int kMaskShift = kChunkBytes;
  static constexpr unsigned kBefore = (1u << kMaskShift) - 1u, kMask = ~kBefore;
  //: A level by one of its chunks: its first chunk in a set and the log2 of its chunks. The levels' first chunks rise.
  struct Level {
    unsigned first, shift;
  };

  __device__ __forceinline__ static Level level_of(const Arguments& args, unsigned chunk) {
    Level out{0u, args.place.shift[0]};
    static_for<Depth - 1>([&](auto i) {
      constexpr int kPlace = decltype(i)::value + 1;
      const unsigned at = args.place.first[kPlace];
      if (chunk >= at) out = {at, args.place.shift[kPlace]};
    });
    return out;
  }

  //: The sum over the lanes of a run up to this one, `at` its place in the run and `most` the run's length: four a step.
  template <class T>
  __device__ __forceinline__ static T running(T x, unsigned at, unsigned most) {
#pragma unroll 1
    for (unsigned h = 1; ops::lane_any(h < most); h *= 4) {
      const T one = ops::lane_up(x, static_cast<int>(h));
      const T two = ops::lane_up(x, static_cast<int>(2 * h));
      const T three = ops::lane_up(x, static_cast<int>(3 * h));
      if (at >= h) x += one;
      if (at >= 2 * h) x += two;
      if (at >= 3 * h) x += three;
    }
    return x;
  }

  //: A task bit guarantees a first iteration. A warp continues while any lane has work. Its copies and stores
  //: remain predicated per lane, including the words it clears while the token is in flight.
  __device__ __forceinline__ static void stage(const Arguments& args, ops::SmemAddr tables,
                                               const Task& task, unsigned thread, unsigned head) {
    const ops::SmemAddr row_base = ops::taken_here(tables);
    const unsigned row_lane = ops::taken_here(thread % kLanes);
    if (ops::lane_any((task.steps & kRows) != 0)) {
      unsigned at = thread / kLanes;
#pragma unroll 1
      do {
        const Job& job = args.jobs[at];
        //: Fetch the strides, offsets and lane count together before either copy needs them.
        const uint2 words = cuda::std::bit_cast<uint2>(job.copies);
        const auto copy = cuda::std::bit_cast<Job::Copies>(
            make_uint2(ops::taken_here(words.x), ops::taken_here(words.y)));
        ops::stage_run_lanes<kChunkBytes>(row_base + copy.rows_at + row_lane * kChunkBytes,
                                          ops::gather_wide(job.rows, head * copy.lines + row_lane, kLineBytes),
                                          row_lane < copy.lanes);
        ops::stage_run_lanes<sizeof(float)>(
            row_base + copy.scales_at + row_lane * static_cast<unsigned>(sizeof(float4)),
            ops::gather_wide(job.scales, head * copy.planes + row_lane, sizeof(float)), row_lane < job.scaled);
        at += kWarps;
      } while (ops::lane_any(at < args.job_count));
    }
    if (ops::lane_any((task.steps & kValues) != 0)) {
      const unsigned lane = ops::taken_here(thread % kLanes);
      const void* row = ops::gather_wide(args.values, head,
                                         args.channels * static_cast<unsigned>(sizeof(__nv_bfloat16)));
      ops::stage_run_lanes<sizeof(std::uint32_t)>(
          ops::taken_here(tables) + args.at.values + lane * sizeof(std::uint32_t),
          ops::gather_wide(row, lane, sizeof(std::uint32_t)), lane < args.channels / 2);
    }
    ops::stage_commit();
    if (ops::lane_any((task.steps & kWords) != 0)) {
      const ops::SmemAddr base = ops::taken_here(tables);
      const unsigned own = ops::taken_here(thread);
      ops::store_shared_u32_if(base + args.at.drops + own * 4u, 0u, own < args.sets);
      unsigned at = own;
#pragma unroll 1
      do {
        ops::store_shared_u32_if(base + args.at.words + at * 4u, 0u, at < args.digits);
        at += kThreads;
      } while (ops::lane_any(at < args.digits));
    }
  }

  //: A chunk's sixteen bytes as a bit a live digit.
  __device__ __forceinline__ static unsigned live_digits(const uint4& bytes) {
    //: FIXED by the byte lanes of a word: a byte's top bit says it is nonzero, and the product gathers the four at the top.
    constexpr unsigned kLow = 0x7F7F7F7Fu, kTop = 0x80808080u, kGather = 0x00204081u;
    const unsigned words[] = {bytes.x, bytes.y, bytes.z, bytes.w};
    unsigned mask = 0;
    static_for<4>([&](auto i) {
      const unsigned word = words[3 - decltype(i)::value];
      const unsigned top = (((word & kLow) + kLow) | word) & kTop;
      mask = __funnelshift_l(top * kGather, mask, 4);
    });
    return mask;
  }

  //: A chunk's live digits and those before it in its level, a word a chunk and set, the sets of a chunk side by side, and
  //: each set's live digits a level. The write's warps zero the word that pads an odd number of sets.
  __device__ __forceinline__ static void masks(const Arguments& args, ops::SmemAddr base,
                                               unsigned thread) {
    const unsigned lane = thread % kLanes;
    unsigned at = thread / kLanes;
#pragma unroll 1
    do {
      const Job& job = args.jobs[at];
      //: The first wait covers all this warp's jobs. Form the addresses while their copies are in flight.
      const unsigned bits = job.chunk_bits, last = (1u << bits) - 1u, chunk = lane & last;
      const unsigned set = job.set + (lane >> bits);
      const ops::SmemAddr source = ops::taken_here(base + job.copies.rows_at + lane * kChunkBytes);
      const bool live = lane < ops::taken_here(job.copies.lanes);
      const ops::SmemAddr row =
          ops::taken_here(base + args.at.masks + (job.first + chunk) * args.mask_row);
      const ops::SmemAddr count =
          ops::taken_here(base + args.at.counts + (set * Layout::kMaxLevels + job.storage) * 4u);
      ops::stage_wait<0>();
      uint4 bytes = make_uint4(0u, 0u, 0u, 0u);
      if (live) bytes = ops::load_shared_vec16(source);
      const unsigned mask = live_digits(bytes);
      const unsigned own = static_cast<unsigned>(ops::bit_count(mask));
      const unsigned total = running(own, chunk, last + 1u);
      ops::store_shared_u32_if(row + set * 4u, (mask << kMaskShift) + total - own, live);
      ops::store_shared_u32_if(count, total, live && chunk == last);
      if (ops::lane_any(job.set == 0))
        ops::store_shared_u32_if(row + args.mask_row - 4u, 0u, live && (args.sets & 1u) != 0);
      at += kWarps;
    } while (ops::lane_any(at < args.job_count));
  }

  //: The earlier sets each set is NOT inside, a bit a set, joined over the chunks. Here and in digits, inactive
  //: lanes load zeros and OR zero into the first word, so a partial warp needs no branch around the reduction.
  __device__ __forceinline__ static void drops(const Arguments& args, ops::SmemAddr base,
                                               const Task& task, unsigned lane) {
    const auto& place = args.place;
    unsigned at = task.drops_at * kLanes + lane;
#pragma unroll 1
    do {
      const unsigned set = at >> place.stride_bits, chunk = at & ((1u << place.stride_bits) - 1u);
      const bool real = at < args.set_chunks && set != 0 && chunk < place.chunks;
      const ops::SmemAddr row = base + args.at.masks + chunk * args.mask_row;
      const unsigned mine = ops::load_shared_u32_if(row + set * 4u, real) & kMask;
      unsigned pair = task.drops_pair;
#pragma unroll 1
      do {
        const uint2 theirs = ops::load_shared_u64_if(row + pair * 8u, real);
        unsigned two = (mine & ~theirs.x) != 0 ? 1u : 0u;
        if ((mine & ~theirs.y) != 0) two |= 2u;
        ops::or_shared_u32(base + args.at.drops + (real ? set : 0u) * 4u, two << (2u * pair));
        pair += args.drops_step;
      } while (ops::lane_any(pair < args.pairs));
      at += kThreads;
    } while (ops::lane_any(at < args.set_chunks));
  }

  //: A set has at most 256^Depth leaves and a visit lists at most 17 sets of pieces.
  using Count = std::conditional_t<Depth == Layout::kMaxLevels, unsigned long long, unsigned>;

  __device__ __forceinline__ static void shares(const Arguments& args, ops::SmemAddr base,
                                                unsigned set, const Stretch& stretch) {
    const unsigned to = stretch.to(args);
    const bool real = set < args.sets;
    unsigned packed = 0, outer = 1, counts[Depth];
    static_for<Depth>([&](auto k) {
      constexpr int kAt = decltype(k)::value;
      counts[kAt] = ops::load_shared_u32_if(
          base + args.at.counts + (set * Layout::kMaxLevels + kAt) * 4u, real);
    });
    static_for<Depth>([&](auto k) {
      constexpr int kAt = decltype(k)::value;
      if constexpr (kAt < Depth - 1) outer *= counts[kAt];
      packed |= ((counts[kAt] - 1u) & 0xFFu) << (8 * kAt);
    });
    //: The outer product is at most 2^24. Only the last multiply can reach 2^32.
    const Count leaves = static_cast<Count>(outer) * counts[Depth - 1];
    constexpr unsigned kTail = (1u << kPieceBits) - 1u;
    const unsigned pieces = static_cast<unsigned>((leaves + kTail) >> kPieceBits);
    //: Split pieces into a whole part and remainder before multiplying by either edge.
    //: The inverse rounds down by at most one quotient unit. The remainder times an edge fits in 32 bits.
    const unsigned down = __umulhi(pieces, args.reciprocal);
    const unsigned rest = pieces - down * args.ctas;
    const bool extra = rest >= args.ctas;
    const unsigned whole = down + static_cast<unsigned>(extra);
    const unsigned remainder = extra ? rest - args.ctas : rest;
    const auto cut = [&](unsigned edge) {
      const unsigned n = remainder * edge;
      const unsigned part = __umulhi(n, args.reciprocal);
      return whole * edge + part + static_cast<unsigned>(n - part * args.ctas >= args.ctas);
    };
    const unsigned low = cut(stretch.from), high = cut(to);
    const Count length = high - low;
    const Count start = running(length, set, args.sets + 1u) - length;
    //: The next start delimits this set's share. For a nonempty share the first leaf's free low bits
    //: give the last piece's final live lane group. Only the last piece of a set can be partial.
    const unsigned last = high == pieces ? (static_cast<unsigned>(leaves) - 1u) & kTail : kTail;
    const unsigned first = (low << kPieceBits) | last;
    const unsigned upper = static_cast<unsigned>(static_cast<unsigned long long>(start) >> 32);
    if (set <= args.sets)
      ops::store_shared_vec16(base + args.at.records + set * static_cast<unsigned>(sizeof(uint4)),
                              make_uint4(static_cast<unsigned>(start), upper, first, packed));
  }

  //: A digit over the warp's pairs of sets: the sets it is live in, joined into its word, and its place in each of their lists.
  __device__ __forceinline__ static void digits(const Arguments& args, ops::SmemAddr base,
                                                const Task& task, unsigned lane) {
    unsigned at = task.digits_at * kLanes + lane;
#pragma unroll 1
    do {
      const bool real = at < args.digits;
      const unsigned chunk = at >> kChunkBits;
      const Level level = level_of(args, chunk);
      const unsigned digit = at - (level.first << kChunkBits), width = 1u << (level.shift + kChunkBits);
      const unsigned one = (1u << kMaskShift) << (at & (kChunkBytes - 1u));
      const unsigned below = one - (1u << kMaskShift);
      const ops::SmemAddr row = base + args.at.masks + chunk * args.mask_row;
      const ops::SmemAddr lists =
          base + args.at.lists + args.sets * (level.first << kChunkBits);
      unsigned pair = task.digits_pair;
#pragma unroll 1
      do {
        const uint2 words = ops::load_shared_u64_if(row + pair * 8u, real);
        const ops::SmemAddr near = lists + 2u * pair * width;
        const auto spot = [&](unsigned mask) {
          return (mask & kBefore) + static_cast<unsigned>(ops::bit_count(mask & below));
        };
        const bool in_near = (words.x & one) != 0, in_far = (words.y & one) != 0;
        ops::store_shared_u8_if(near + spot(words.x), digit, in_near);
        ops::store_shared_u8_if(near + width + spot(words.y), digit, in_far);
        unsigned two = in_near ? 1u : 0u;
        if (in_far) two |= 2u;
        ops::or_shared_u32(base + args.at.words + (real ? at : 0u) * 4u, two << (2u * pair));
        pair += args.digits_step;
      } while (ops::lane_any(pair < args.pairs));
      at += kThreads;
    } while (ops::lane_any(at < args.digits));
  }

  //: The visit's tables from its staged token, whole at the rendezvous this ends with. A step's addresses are formed by the
  //: warps that have it: what they share is taken anew in each, so nothing of a step is lifted out of its branch.
  __device__ __forceinline__ static void run(const Arguments& args, ops::SmemAddr tables,
                                             const Task& task, unsigned thread, const Stretch& stretch,
                                             Cursor& trace) {
    //: Only the step bits are needed before staging. Fetch the tile and pair indices under the copies.
    const Task& indices = args.tasks[ops::taken_here(thread / kLanes)];
    if (ops::lane_any((task.steps & kRows) != 0)) {
      masks(args, ops::taken_here(tables), ops::taken_here(thread));
    } else {
      ops::stage_wait<0>();
    }
    if constexpr (Stamp > 0) trace.stamp(warpline::id(warpline::kPhaseBegin, stamps::kMaskJoin));
    ops::rendezvous();
    if (ops::lane_any((task.steps & kDrops) != 0))
      drops(args, ops::taken_here(tables), indices, ops::taken_here(thread % kLanes));
    if (ops::lane_any((task.steps & kShares) != 0))
      shares(args, ops::taken_here(tables), ops::taken_here(thread % kLanes), stretch);
    if (ops::lane_any((task.steps & kDigits) != 0))
      digits(args, ops::taken_here(tables), indices, ops::taken_here(thread % kLanes));
    if constexpr (Stamp > 0) trace.stamp(warpline::id(warpline::kPhaseBegin, stamps::kListJoin));
    ops::rendezvous();
  }
};

}  // namespace fsla::decode::blackwell
