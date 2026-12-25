// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A warp's runs and the lanes' pieces (docs/guides/blackwell/readout.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/warp.cuh"

namespace fsla::readout::blackwell {

//: FIXED by the Blackwell role split, two warps per sub-partition.
inline constexpr unsigned kWarps = 8;
inline constexpr unsigned kThreads = kWarps * ops::kBallotLanes;
//: FIXED by the 16-byte BF16 store.
inline constexpr unsigned kPiece = 8;
//: FIXED by the run shape in docs/specs/kernels/readout/blackwell.md.
inline constexpr unsigned kRowGroup = 16;
//: FIXED by the prefill contract.
inline constexpr unsigned kMaxChannels = 128;
inline constexpr unsigned kNumFloats = kRowGroup * kMaxChannels;
inline constexpr unsigned kMaxRows = kNumFloats / kPiece;

//: The high product with floor((2^32 - 1) / size) misses the quotient by at most one.
struct Stride {
  unsigned size, reciprocal;

  static constexpr Stride of(unsigned size) { return {size, ~0u / size}; }

  __host__ __device__ constexpr unsigned quotient(unsigned index) const {
    const auto q = static_cast<unsigned>((std::uint64_t{index} * reciprocal) >> 32);
    return q + (index - q * size >= size);
  }
};

struct Piece {
  unsigned row, group;
};

struct Run {
  unsigned input, output, rows;
};

struct Walk {
  unsigned tokens, rows;
  Stride runs, heads, groups, blocks;
  unsigned whole, extra;
  Piece step;

  static constexpr Walk open(unsigned batch, unsigned tokens, unsigned heads, unsigned channels,
                             unsigned sms) {
    const unsigned rows = kRowGroup * (kMaxChannels / channels);
    const unsigned runs = 1 + (tokens - 1) / rows;
    const unsigned count = batch * heads * runs;
    const unsigned blocks = count < sms ? count : sms;
    const unsigned groups = channels / kPiece;
    return {tokens,
            rows,
            Stride::of(runs),
            Stride::of(heads),
            Stride::of(groups),
            Stride::of(blocks),
            count / blocks,
            count % blocks,
            {ops::kBallotLanes / groups, ops::kBallotLanes % groups}};
  }

  __host__ __device__ constexpr unsigned cut(unsigned block) const {
    return block * whole + blocks.quotient(block * extra);
  }

  __host__ __device__ constexpr Run run(unsigned index) const {
    const unsigned plane = runs.quotient(index);
    const unsigned token = (index - plane * runs.size) * rows;
    const unsigned batch = heads.quotient(plane);
    const unsigned first = (batch * (tokens - 1) + token) * heads.size + plane;
    return {plane * tokens + token, first, tokens - token < rows ? tokens - token : rows};
  }

  __host__ __device__ constexpr Piece start(unsigned lane) const {
    const unsigned row = groups.quotient(lane);
    return {row, lane - row * groups.size};
  }

  __host__ __device__ constexpr Piece advance(Piece here) const {
    const unsigned group = here.group + step.group;
    const bool carry = group >= groups.size;
    return {here.row + step.row + carry, carry ? group - groups.size : group};
  }
};

}  // namespace fsla::readout::blackwell
