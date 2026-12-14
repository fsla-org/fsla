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

struct List {
  unsigned mask;
  int end, total;

  __device__ static List make(unsigned mask) {
    const int end = ops::lane_prefix_incl<ops::kBallotLanes>(ops::bit_count(mask));
    return {mask, end, ops::lane_broadcast(end, ops::kBallotLanes - 1)};
  }

  __device__ int select(int index) const {
    int owner = 0;
    static_for<5>([&](auto i) {
      const int mid = owner + (16 >> i);
      if (ops::lane_broadcast(end, mid - 1) <= index) owner = mid;
    });
    const auto word = ops::lane_broadcast(mask, owner);
    const int stop = ops::lane_broadcast(end, owner);
    return owner * ops::kBallotLanes + ops::nth_set_bit(word, index - stop + ops::bit_count(word));
  }
};

template <int Depth>
struct MaskWords {
  unsigned word[Depth];
  Digits digits;

  __device__ unsigned intersect(unsigned valid) const {
    static_for<Depth>([&](auto i) { valid &= word[i]; });
    return valid;
  }
};

//: The ranges are contiguous by digit within each token word, including extent-one aliases.
template <int Depth, int Window, bool Read>
struct Listing {
  const Arguments& args;
  Box<Depth> box;
  Digits extent_bits;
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
    return {args,
            box,
            packed,
            span,
            (1 << args.grid.volume) >> bits(span),
            Read ? args.group : 1,
            (static_cast<unsigned>(args.tokens) + 31) / 32,
            lane};
  }

  __device__ Digits start(int tile) const {
    return box.origin | box.local(tile * span, Read ? box.read : box.fold);
  }

  __device__ unsigned valid(int window) const {
    const unsigned begin = static_cast<unsigned>(window) * Window + lane * 32;
    const int live = max(0, min(32, args.tokens - static_cast<int>(begin)));
    return live == 0 ? 0 : ~0u >> (32 - live);
  }

  __device__ MaskWords<Depth> load(Ticket ticket) const {
    const auto at = start(ticket.tile);
    const auto row = ticket.window * (Window / 32) + lane;
    const unsigned index = box.head * words + row;
    const auto& planes = Read ? args.read[ticket.head] : args.write;
    MaskWords<Depth> result;
    result.digits = at;
    static_for<Depth>([&](auto i) {
      const auto shift = digit(extent_bits, i);
      const auto width = digit(args.grid.widths, i) - shift;
      const auto* base = shift ? planes.ranges[i] : planes.masks[i];
      const auto offset = (static_cast<std::uint64_t>(index) << width) + (digit(at, i) >> shift);
      const bool present = base != nullptr && static_cast<unsigned>(row) < words;
      const auto* p = present ? base + offset : nullptr;
      result.word[i] = ops::load_global_u32_if(p, present, ~0u);
    });
    return result;
  }
};

}  // namespace fsla::carry::blackwell
