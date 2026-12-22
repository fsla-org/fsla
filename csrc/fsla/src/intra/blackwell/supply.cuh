// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A supply lane: a ring's stages refilled as they are released (docs/guides/blackwell/intra.md#a-supply-lanes-order).
#pragma once

#include "common/atoms/copy.cuh"
#include "intra/blackwell/storage.cuh"
#include "intra/blackwell/walk.cuh"

namespace fsla::intra::blackwell {

template <class S, int Depth, int Widest>
struct Supply {
  Handoffs& edges;
  const Arguments& args;
  const Walk& walk;
  bool lead;

  //: A write stage: each of its levels' rows of the write tile, as the bundle stores them, one bulk copy a level.
  __device__ __forceinline__ void write() const {
    const auto& fit = args.fit;
    const unsigned row = walk.plane * (args.tokens / Layout::kWriteTile) + walk.tile;
    Ring ring{};
    walk.each(fit, args.read_terms, [&](const Visit& at) {
#pragma unroll 1
      for (int stage = 0; stage < fit.pair_stages; ++stage) {
        const int from = fit.in_hand == 1 ? 2 * stage : 0;
        const int past = fit.in_hand == 1 && from + 2 < Depth ? from + 2 : Depth;
        const ops::SmemAddr full = ops::smem_addr(&ready(edges, ring.index));
        Turn{ring.lap}.acquire(released(edges, ring.index));
        unsigned bytes = 0;
#pragma unroll 1
        for (int l = from; l < past; ++l) bytes += args.widths[l] * Layout::kWriteTile;
        if (lead) ops::mbar_expect_bytes(full, {bytes});

        ops::SmemAddr to = S::write(fit, ring.index);
#pragma unroll 1
        for (int l = from; l < past; ++l) {
          const unsigned level = args.widths[l] * Layout::kWriteTile;
          const std::uint64_t at_row = std::uint64_t{row + at.tile} * level;
          if (lead) ops::stage_bulk(to, args.write[l] + at_row, {level}, full);
          to += Layout::widened(Widest) * level;
        }
        ring.advance(fit.depth * fit.pair_stages);
      }
    });
  }

  //: A values stage: the write tile's 64-channel slices through the tensor map, then its write factors.
  __device__ __forceinline__ void values() const {
    const auto& fit = args.fit;
    constexpr unsigned kFactors = Layout::kWriteTile * sizeof(float);
    constexpr unsigned kCopied = S::kLayout.values_copied();
    constexpr int kSlices = S::kLayout.value_slices();
    const float* const factors = args.write_factor + (walk.plane * args.tokens + walk.token);
    //: the values alone hold a sequence's heads a token at a time
    const int head = walk.plane % args.heads;
    const int line = walk.plane / args.heads * args.tokens + walk.token;
    //: the tile pair's first write stage: its barrier is the values' too
    Ring ring{}, write{};
    walk.each(fit, args.read_terms, [&](const Visit& at) {
      const unsigned stage = Handoffs::kValues + ring.index;
      const ops::SmemAddr full = ops::smem_addr(&ready(edges, write.index));
      const int token = at.tile * Layout::kWriteTile;
      Turn{ring.lap}.acquire(released(edges, stage));
      if (lead) ops::mbar_expect_bytes(full, {kCopied});

      const ops::SmemAddr to = S::values(ring.index);
#pragma unroll
      for (int slice = 0; slice < kSlices; ++slice)
        if (lead)
          ops::stage_box_3d(to + slice * Layout::kSliceBytes, args.values_map,
                            slice * Layout::kSliceChannels, head, line + token, full);
      if (lead) ops::stage_bulk(to + S::kLayout.factors(), factors + token, {kFactors}, full);
      ring.advance(fit.depth);
#pragma unroll 1
      for (int s = 0; s < fit.pair_stages; ++s) write.advance(fit.depth * fit.pair_stages);
    });
  }
};

}  // namespace fsla::intra::blackwell
