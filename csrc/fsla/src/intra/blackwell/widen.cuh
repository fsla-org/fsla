// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The widening warp: where every level has 16 digits, a write stage's rows, bytes to BF16 in place (docs/guides/blackwell/intra.md#the-widening-warp).
#pragma once

#include "common/atoms/copy.cuh"
#include "common/atoms/math.cuh"
#include "intra/blackwell/storage.cuh"
#include "intra/blackwell/walk.cuh"

namespace fsla::intra::blackwell {

template <class S, int Depth>
struct Widen {
  static constexpr int kLines = Layout::kWriteTile / ops::kBallotLanes;

  Handoffs& edges;
  const Arguments& args;
  const Walk& walk;
  int lane;
  bool lead;

  //: Eight of a token's bytes as a line of BF16.
  __device__ __forceinline__ static uint4 half(std::uint32_t low, std::uint32_t high) {
    const uint2 a = ops::scaled_byte_pairs(low), b = ops::scaled_byte_pairs(high);
    return {a.x, a.y, b.x, b.y};
  }

  //: A level's rows from `at`: a token's 16 bytes become digits 0 to 7 in their own place and 8 to 15 a digit block
  //: on, where no byte landed, so no lane writes what another has yet to read.
  __device__ __forceinline__ void widen(ops::SmemAddr at) const {
    constexpr int kNext = ops::kBallotLanes * S::kLineBytes;
    const ops::SmemAddr line = at + lane * S::kLineBytes;
    uint4 held = ops::load_shared_vec16(line);
    //: a line's load is issued behind the first half of the line before it, which hides it in the fewest registers
#pragma unroll
    for (int i = 0; i < kLines; ++i) {
      const ops::SmemAddr to = line + i * kNext;
      ops::store_shared_vec16(to, half(held.x, held.y));
      const uint4 next = i + 1 < kLines ? ops::load_shared_vec16(to + kNext) : uint4{};
      ops::store_shared_vec16(to + S::kBlock, half(held.z, held.w));
      held = next;
    }
  }

  //: The write ring's stages in the supply lane's order, each once its copies have landed: a pair of levels each
  //: with one term in hand, every level each with several.
  __device__ __forceinline__ void run() const {
    const auto& fit = args.fit;
    const int stages = walk.visits(fit) * fit.pair_stages;
    const int step = fit.in_hand == 1 ? 2 : Depth;
    Ring ring{};
    int level = 0;
#pragma unroll 1
    for (int stage = 0; stage < stages; ++stage) {
      Turn{ring.lap}.wait(ready(edges, ring.index));
      const ops::SmemAddr rows = S::write(fit, ring.index);
      const int past = level + step < Depth ? level + step : Depth;
#pragma unroll 1
      for (; level < past; ++level) widen(rows + args.level[level].lines * S::kLineBytes);
      if (level == Depth) level = 0;
      ops::async_fence();
      ops::warp_sync();
      arrive(ready(edges, Handoffs::kWidened + ring.index), lead);
      ring.advance(fit.depth * fit.pair_stages);
    }
  }
};

}  // namespace fsla::intra::blackwell
