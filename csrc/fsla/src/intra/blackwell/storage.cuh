// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The intra's shared tiles and the rings inside the stages tile (docs/guides/blackwell/intra.md#shared-memory).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/address.cuh"
#include "common/atoms/mma.cuh"
#include "common/smem_layout.cuh"
#include "intra/blackwell/handoff.cuh"

namespace fsla::intra::blackwell {

struct Controls;
struct Stages;

// RUN-TIME TILE Stages: TENANTS the values ring's stages, each its slices, its ones and its write factors, then the
// write ring's stages, and the zeroed digit block at the tile's end; DECIDED BY the launch's fit of the call's widths
// and terms (plan::IntraLayout::fit); NOT COMPILE TIME BECAUSE the levels a write stage holds and the tile pairs each
// ring holds are the call's.
template <class Bt, int Channels>
struct Storage {
  static constexpr Layout kLayout{Channels};
  static constexpr int kLineBytes = sizeof(uint4);
  static constexpr int kTile = Layout::kCoreLines * Layout::kLineBytes;

  static constexpr int kBlock = Layout::kWriteTile * Layout::kBlockDigits;

  using Tiles = SmemLayout<Bt, 1, One<Controls, Handoffs>, Rest<Stages, std::uint8_t>>;
  //: The rings start on a swizzle tile and end before the zeroed block.
  static constexpr std::int64_t kRingBytes = Tiles::template kCount<Stages> - kTile - kBlock;
  static_assert(kRingBytes >= Layout::kLeastDepth * kLayout.pair_bound());

  //: Past every write stage, so a 16-digit level's second K half is a forward distance.
  __device__ static ops::SmemAddr zeros() {
    return ops::smem_addr(Tiles::template get<Stages>()) + Tiles::template kCount<Stages> - kBlock;
  }

  __device__ static ops::SmemAddr rings() {
    return (ops::smem_addr(Tiles::template get<Stages>()) + kTile - 1) / kTile * kTile;
  }

  __device__ static ops::SmemAddr values(int stage) {
    return rings() + stage * kLayout.values_stage();
  }

  __device__ static ops::MatrixDescriptor digits(ops::SmemAddr rows, unsigned leading) {
    return ops::MatrixDescriptor::mn<0>(rows / kLineBytes, leading / kLineBytes,
                                        Layout::kLineBytes / kLineBytes);
  }

  __device__ static ops::MatrixDescriptor lines(ops::SmemAddr rows) {
    return ops::MatrixDescriptor::mn<Layout::kLineBytes>(
        rows / kLineBytes, Layout::kSliceBytes / kLineBytes, kTile / kLineBytes);
  }

  __device__ static ops::SmemAddr write(const plan::IntraFit& fit, int stage) {
    return values(fit.depth) + stage * fit.stage_bytes;
  }
};

}  // namespace fsla::intra::blackwell
