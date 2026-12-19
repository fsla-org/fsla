// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The intra's shared tiles and the rings inside the stages tile (docs/guides/blackwell/intra.md#shared-memory).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/address.cuh"
#include "common/smem_layout.cuh"
#include "intra/blackwell/handoff.cuh"

namespace fsla::intra::blackwell {

struct Controls;
struct Zeros;
struct Stages;

// RUN-TIME TILE Stages: TENANTS the values ring's stages, each its slices, its ones and its write factors, then the
// write ring's stages; DECIDED BY the launch's fit of the call's widths and terms (plan::IntraLayout::fit); NOT
// COMPILE TIME BECAUSE the levels a write stage holds and the tile pairs each ring holds are the call's.
template <class Bt, int Channels>
struct Storage {
  static constexpr Layout kLayout{Channels};
  static constexpr int kLineBytes = sizeof(uint4);
  static constexpr int kTile = Layout::kCoreLines * Layout::kLineBytes;

  using Tiles =
      SmemLayout<Bt, 1, One<Controls, Handoffs>,
                 Fixed<Zeros, uint4, Layout::kWriteTile * Layout::kBlockDigits / kLineBytes>,
                 Rest<Stages, std::uint8_t>>;
  //: The rings start on a swizzle tile, so the fit is given the stages tile less one.
  static constexpr std::int64_t kRingBytes = Tiles::template kCount<Stages> - kTile;
  static_assert(kRingBytes >= Layout::kLeastDepth * kLayout.pair_bound());

  __device__ static ops::SmemAddr rings() {
    return (ops::smem_addr(Tiles::template get<Stages>()) + kTile - 1) / kTile * kTile;
  }

  __device__ static ops::SmemAddr values(int stage) {
    return rings() + stage * kLayout.values_stage();
  }

  __device__ static ops::SmemAddr write(const plan::IntraFit& fit, int stage) {
    return values(fit.depth) + stage * fit.stage_bytes;
  }
};

}  // namespace fsla::intra::blackwell
