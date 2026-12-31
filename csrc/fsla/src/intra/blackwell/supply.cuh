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

  //: A narrow level lands as one block. Wider rows land as one or two swizzled panels.
  __device__ __forceinline__ void write() const {
    const auto& fit = args.fit;
    const unsigned first = walk.plane * args.tokens + walk.token;
    resource::Ring ring{};
    walk.each(fit, args.read_terms, [&](const Visit& at) {
#pragma unroll 1
      for (int stage = 0; stage < fit.pair_stages; ++stage) {
        const int from = fit.in_hand == 1 ? 2 * stage : 0;
        const int past = fit.in_hand == 1 && from + 2 < Depth ? from + 2 : Depth;
        const ops::SmemAddr full = ops::smem_addr(&edges.credit[ring.stage()].ready);
        edges.credit[ring.stage()].reserve(ring.parity());
        unsigned bytes = 0;
#pragma unroll 1
        for (int l = from; l < past; ++l) bytes += args.widths[l] * Layout::kWriteTile;
        if (lead) ops::mbar_expect_bytes(full, {bytes});

        ops::SmemAddr to = S::write(fit, ring.stage());
#pragma unroll 1
        for (int l = from; l < past; ++l) {
          const unsigned width = args.widths[l];
          const unsigned token = first + at.tile * Layout::kWriteTile;
          const bool narrow = width == Layout::kBlockDigits;
          ops::stage_bulk_if(to, args.write[l] + std::uint64_t{token} * Layout::kBlockDigits,
                             {S::kBlock}, full, lead && narrow);
          if constexpr (Widest > Layout::kBlockDigits) {
            ops::stage_box_3d_if(to, args.write_map[l], 0, token, 0, full, lead && !narrow);
            if constexpr (Widest > kPanelDigits)
              ops::stage_box_3d_if(to + Layout::kWriteTile * kPanelDigits, args.write_map[l],
                                   kPanelDigits, token, 0, full, lead && width > kPanelDigits);
          }
          to += Layout::widened(Widest) * width * Layout::kWriteTile;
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
    resource::Ring ring{}, write{};
    walk.each(fit, args.read_terms, [&](const Visit& at) {
      const unsigned stage = Handoffs::kValues + ring.stage();
      const ops::SmemAddr full = ops::smem_addr(&edges.credit[write.stage()].ready);
      const int token = at.tile * Layout::kWriteTile;
      edges.credit[stage].reserve(ring.parity());
      if (lead) ops::mbar_expect_bytes(full, {kCopied});

      const ops::SmemAddr to = S::values(ring.stage());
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
