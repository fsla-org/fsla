// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The order every role of the intra's CTA steps alike (docs/guides/blackwell/intra.md#the-stage-graph).
#pragma once

#include <cuda_runtime.h>

#include "intra/blackwell/handoff.cuh"
#include "intra/blackwell/launch.cuh"

namespace fsla::intra::blackwell {

//: One tile pair of one group: its place in the CTA's order and which edges of a group and a read block it is.
struct Visit {
  unsigned index, block;
  int read, tile, term, in_hand;
  bool first_of_group, last_of_group, first_of_block, last_of_block;
};

//: The group a tile pair hands over to: where its slices are read and its terms, or none.
struct Following {
  bool any;
  int read, term, in_hand;
};

//: A stage's place in a ring whose depth is the call's.
struct Ring {
  unsigned index, lap;

  __host__ __device__ constexpr void advance(unsigned depth) {
    if (++index == depth) index = 0, ++lap;
  }
};

//: The tile pairs of the CTA's two read blocks, the shorter first, zero where a block holds no token; the two
//: blocks' numbers and the window's tokens; its first token and tile on the call's axis; the write plane, a
//: sequence's heads together.
struct Walk {
  int tiles[2];
  int sooner, later, held;
  int token, tile, plane;

  __host__ __device__ constexpr int blocks() const { return (tiles[0] > 0) + (tiles[1] > 0); }

  __host__ __device__ constexpr int visits(const plan::IntraFit& fit) const {
    return fit.groups * (tiles[0] + tiles[1]);
  }

  //: The CTAs of one write head: its windows' pairs of read blocks.
  template <int Window>
  __host__ __device__ static constexpr int places(int tokens) {
    return Window / (2 * Layout::kReadBlock) * (1 + (tokens - 1) / Window);
  }

  //: The grid is one axis: a write plane's CTAs together.
  template <int Window>
  __host__ __device__ static constexpr Walk open(int tokens, int block) {
    constexpr int kPairs = Window / (2 * Layout::kReadBlock);
    const int plane = block / places<Window>(tokens), place = block % places<Window>(tokens);
    const int pair = place % kPairs, window = place / kPairs;
    const int left = tokens - window * Window;
    const int held = left < Window ? left : Window;
    const int tiles = (held + Layout::kWriteTile - 1) / Layout::kWriteTile;
    const int reads[2] = {pair, Window / Layout::kReadBlock - 1 - pair};
    Walk out{{},   reads[0],        reads[1],
             held, window * Window, window * (Window / Layout::kWriteTile),
             plane};
    for (int b = 0; b < 2; ++b) {
      const int reach = 2 * reads[b] + 2;
      out.tiles[b] = reads[b] * Layout::kReadBlock < held ? (reach < tiles ? reach : tiles) : 0;
    }
    return out;
  }

  //: Every lane holds these alike: made the warp's, so no thread register carries them.
  __device__ __forceinline__ Walk uniform() const {
    return {{ops::warp_uniform(tiles[0]), ops::warp_uniform(tiles[1])},
            ops::warp_uniform(sooner),
            ops::warp_uniform(later),
            ops::warp_uniform(held),
            ops::warp_uniform(token),
            ops::warp_uniform(tile),
            ops::warp_uniform(plane)};
  }

  //: After a group's last tile pair comes its block's next group, or the later block's first group.
  __device__ __forceinline__ Following following(const plan::IntraFit& fit, int terms,
                                                 const Visit& at) const {
    const int past = at.term + fit.in_hand;
    const bool more = past < terms;
    const bool across = !more && at.block == 0 && tiles[1] > 0;
    const int term = more ? past : 0;
    const int left = terms - term;
    return {at.last_of_group && (more || across), more ? at.read : later, term,
            left < fit.in_hand ? left : fit.in_hand};
  }

  template <class Body>
  __device__ __forceinline__ void each(const plan::IntraFit& fit, int terms, Body body) const {
    unsigned index = 0;
#pragma unroll 1
    for (unsigned block = 0; block < 2; ++block) {
      //: a select, never a run-time index into the pair
      const int count = block ? tiles[1] : tiles[0];
      const int read = block ? later : sooner;
#pragma unroll 1
      for (int group = 0; group < fit.groups; ++group) {
        const int left = terms - group * fit.in_hand;
        const int in_hand = left < fit.in_hand ? left : fit.in_hand;
        const bool first = group == 0, last = group == fit.groups - 1;
#pragma unroll 1
        for (int tile = 0; tile < count; ++tile, ++index) {
          const bool head = tile == 0, tail = tile == count - 1;
          body(Visit{index, block, read, tile, group * fit.in_hand, in_hand, head, tail,
                     first && head, last && tail});
        }
      }
    }
  }
};

//: A level's Gram steps: one a slice.
__host__ __device__ constexpr int level_steps(int width) {
  return (width + Layout::kSliceDigits - 1) / Layout::kSliceDigits;
}

__device__ __forceinline__ Signal& ready(Handoffs& edges, unsigned index) {
  return edges.edge[index].ready;
}

__device__ __forceinline__ Signal& released(Handoffs& edges, unsigned index) {
  return edges.edge[index].released;
}

//: The leader publishes the whole warp's work after every lane has fenced its accesses.
__device__ __forceinline__ void arrive(Signal& signal, bool lead) {
  ops::warp_sync();
  if (lead) ops::mbar_arrive(ops::smem_addr(&signal));
}

}  // namespace fsla::intra::blackwell
