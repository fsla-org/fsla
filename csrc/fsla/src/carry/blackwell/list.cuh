// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One word of each level per lane. Each reader owns a tile and term.
// See docs/guides/blackwell/carry.md.
#pragma once

#include "carry/blackwell/launch.cuh"
#include "common/atoms/memory.cuh"
#include "common/static_for.cuh"

namespace fsla::carry::blackwell {

//: A page is the 32 mask words a warp's lanes hold: kPage tokens of the call.
struct Ticket {
  int page, tile, g;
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
  int span, tiles, read_terms;
  unsigned stagger, words;
  int lane;
  unsigned long long mask_base[Depth];

  __host__ __device__ static const unsigned* plane(const Routes& routes, int level,
                                                   unsigned shift) {
    return shift ? routes.ranges[level] : routes.masks[level];
  }

  __host__ __device__ static Listing open(const Arguments& args, Box<Depth> box, int lane) {
    const auto& side = Read ? args.record->read : args.record->fold;
    Digits packed = 0;
    int span = 1;
    static_for<Depth>([&](auto i) {
      const unsigned extent = side.extent[i];
      packed |= bits(extent) << (8 * i);
      span *= extent;
    });
    unsigned outer = 0, used = 0;
    if constexpr (Read)
      static_for<Depth>([&](auto j) {
        const auto i = side.order[j];
        const auto width = bits(digit(box.mask, i) + 1u);
        outer |= (digit(box.origin, i) >> width) << used;
        used += digit(args.grid.widths, i) - width;
      });
    const auto stagger = outer * span & ((1u << args.grid.volume) - 1);
    const auto origin = [&](int tile) {
      tile ^= stagger >> bits(span);
      return box.origin | box.local(tile * span, Read ? box.read : box.fold);
    };

    Listing result{args,
                   box,
                   packed,
                   origin(lane),
                   origin(lane + ops::kBallotLanes),
                   span,
                   (1 << args.grid.volume) >> bits(span),
                   Read ? args.read_terms : 1,
                   stagger,
                   static_cast<unsigned>(args.tokens) / 32,
                   lane,
                   {}};
    static_assert(plan::kMaxReadTerms <= ops::kBallotLanes);
    const auto& routes = Read ? args.read[lane < args.read_terms ? lane : 0] : args.write;
    static_for<Depth>([&](auto i) {
      const auto* base = plane(routes, i, digit(packed, i));
      result.mask_base[i] = reinterpret_cast<unsigned long long>(base);
    });
    return result;
  }

  __device__ Digits start(unsigned tile) const {
    const int src = tile % ops::kBallotLanes;
    return ops::lane_broadcast(tile < ops::kBallotLanes ? low : high, src);
  }

  //: Consecutive ranks fill the low bits of an aligned tile group. The
  //: group and rank contribute disjoint bits to every projected column.
  template <int Count>
  struct Schedule {
    Digits offset[Count];
    unsigned column[Depth][Count], limit[Depth][Count], stride[Depth];

    struct Group {
      MaskWords<Depth> entry[Count];
    };

    __host__ __device__ void prepare(const Listing& list, unsigned lists, unsigned member = 0) {
      static_for<Depth>([&](auto i) {
        const auto pitch = list.args.tile_bytes[i] >> (4 + digit(list.extent_bits, i));
        if constexpr (Read)
          stride[i] = ops::warp_uniform(pitch);
        else
          stride[i] = pitch;
      });
      static_for<Count>([&](auto j) {
        const unsigned index = Read ? j : member + 2 * j;
        const auto delta = list.box.local(index * list.span, Read ? list.box.read : list.box.fold);
        offset[j] = delta;
        static_for<Depth>([&](auto i) {
          const auto field = digit(delta, i);
          column[i][j] = field >> digit(list.extent_bits, i);
          if constexpr (!Read) limit[i][j] = index < lists && list.mask_base[i] ? list.words : 0;
        });
      });
    }

    __device__ Group fetch(const Listing& list, Ticket ticket) const {
      Group group;
      const auto at = list.start(ticket.tile);
      const unsigned row = ticket.page * 32 + list.lane;
      //: Readers visit the same term in all lanes. Tail lanes alias the final valid word
      //: and contribute zero at intersection, keeping the plane-presence test uniform.
      const unsigned index = list.box.head * list.words + (Read ? min(row, list.words - 1) : row);
      static_for<Count>([&](auto j) { group.entry[j].live = row < list.words; });
      static_for<Depth>([&](auto i) {
        const auto shift = digit(list.extent_bits, i);
        const auto plane =
            Read ? ops::lane_broadcast(list.mask_base[i], ticket.g) : list.mask_base[i];
        const auto base = plane + std::uint64_t{index} * stride[i];
        const auto first = digit(at, i) >> shift;
        static_for<Count>([&](auto j) {
          const auto address = base + std::uint64_t{first + column[i][j]} * 4;
          const auto* p = reinterpret_cast<const unsigned*>(address);
          const bool present = Read ? plane != 0 : row < limit[i][j];
          group.entry[j].word[i] = ops::load_global_u32_if(p, present, ~0u);
        });
      });
      return group;
    }
  };
};

//: Masks are reversed once. The highest remaining bit is the earliest token in each word.
//: A listed token is its index in the call: its page's first token plus its place in the page.
__device__ inline unsigned compact(unsigned& mask, unsigned first, unsigned lane, unsigned size,
                                   ops::SmemAddr dst) {
  unsigned count = 0;
  const auto below = ops::lanes_below();
#pragma unroll 1
  while (const auto vote = ops::lane_ballot(mask && count < size)) {
    const auto round =
        Round::place(count, size, ops::bit_count(vote & below), ops::bit_count(vote), mask != 0);
    const auto bit = ops::last_set(mask);
    ops::store_shared_u32_if(dst + 4 * round.rank, first + lane * 32 + (31 - bit), round.take);
    mask ^= round.take ? 1u << bit : 0u;
    count = round.count;
  }
  return count;
}

}  // namespace fsla::carry::blackwell
