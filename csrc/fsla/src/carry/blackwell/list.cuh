// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One word of each level per lane. Compaction keeps reader IDs across heads of one tile.
// See docs/guides/blackwell/carry.md.
#pragma once

#include "carry/blackwell/launch.cuh"
#include "common/atoms/memory.cuh"
#include "common/static_for.cuh"

namespace fsla::carry::blackwell {

struct Ticket {
  int window, tile, head;

  __host__ __device__ constexpr bool advance(int heads, int stride, int tiles, int first,
                                             int run = 1) {
    if (++head < heads) return false;
    head = 0;
    ++tile;
    if ((tile & (run - 1)) == 0) tile += (stride - 1) * run;
    if (tile < tiles) return false;
    tile = first;
    ++window;
    return true;
  }
};

struct Round {
  int rank, count;
  bool take;

  __host__ __device__ static constexpr Round place(int count, int size, int below, int votes,
                                                   bool present) {
    const int rank = count + below;
    const int end = count + votes;
    return {rank, end < size ? end : size, present && rank < size};
  }
};

template <int Depth>
struct MaskWords {
  unsigned word[Depth];
  Digits digits;
  bool live;

  __device__ unsigned intersect() const {
    unsigned valid = live ? ~0u : 0u;
    static_for<Depth>([&](auto i) { valid &= word[i]; });
    return valid;
  }
};

//: The ranges are contiguous by digit within each token word, including extent-one aliases.
template <int Depth, int Window, bool Read>
struct Listing {
  const Arguments& args;
  Box<Depth> box;
  Digits extent_bits, low, high;
  int span, tiles, heads;
  unsigned words;
  int lane;

  __device__ static Listing open(const Arguments& args, Box<Depth> box, int lane) {
    const auto& side = Read ? args.record->read : args.record->fold;
    Digits packed = 0;
    int span = 1;
    static_for<Depth>([&](auto i) {
      const unsigned extent = side.extent[i];
      packed |= bits(extent) << (8 * i);
      span *= extent;
    });
    const auto origin = [&](int tile) {
      return box.origin | box.local(tile * span, Read ? box.read : box.fold);
    };
    return {args,
            box,
            packed,
            origin(lane),
            origin(lane + ops::kBallotLanes),
            span,
            (1 << args.grid.volume) >> bits(span),
            Read ? args.group : 1,
            static_cast<unsigned>(args.tokens) / 32,
            lane};
  }

  __device__ Digits start(int tile) const {
    const int src = tile % ops::kBallotLanes;
    return ops::lane_broadcast(tile < ops::kBallotLanes ? low : high, src);
  }

  __device__ MaskWords<Depth> load(Ticket ticket) const {
    const auto at = start(ticket.tile);
    const auto row = ticket.window * (Window / 32) + lane;
    const unsigned index = box.head * words + row;
    const auto& planes = Read ? args.read[ticket.head] : args.write;
    MaskWords<Depth> result;
    result.digits = at;
    result.live = static_cast<unsigned>(row) < words;
    static_for<Depth>([&](auto i) {
      const auto shift = digit(extent_bits, i);
      const auto* base = shift ? planes.ranges[i] : planes.masks[i];
      const auto stride = args.tile_bytes[i] >> (4 + shift);
      const auto column = (digit(at, i) >> shift) * 4;
      const auto start = reinterpret_cast<std::uintptr_t>(base) + column;
      const auto* p = reinterpret_cast<const unsigned*>(start + std::uint64_t{index} * stride);
      const bool present = base != nullptr && result.live;
      result.word[i] = ops::load_global_u32_if(p, present, ~0u);
    });
    return result;
  }
};

}  // namespace fsla::carry::blackwell
