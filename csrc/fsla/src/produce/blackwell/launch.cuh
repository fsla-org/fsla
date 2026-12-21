// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// What a producer launch hands its CTAs (docs/specs/kernels/producer/blackwell.md).
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "plan/produce_layout.h"

namespace fsla::produce::blackwell {

using Layout = plan::ProduceLayout;

//: FIXED by the boxes a weight run is copied in: 8 << k of its lines, k below 6, the largest a whole tile.
inline constexpr int kBoxes = plan::ProduceLayout::kBoxes;
//: FIXED by the registry's solve codes (fsla/ops/produce.py).
inline constexpr int kSoftmax = 0, kEntmax15 = 1, kSparsemax = 2;
//: FIXED by the sides a head has: its write and its read terms.
inline constexpr int kSides = 1 + Layout::kMaxTerms;
inline constexpr std::uint8_t kNoCount = 255;

//: The operands' tensor maps: the hidden states by token block, a weights tensor by 8 << k columns.
struct Maps {
  CUtensorMap hidden;
  CUtensorMap weights[2][kBoxes];
};

struct Planes {
  std::uint8_t* digits[2];
  float* scale[2];
  std::uint32_t* mask[2];
  std::int8_t* lo[2];
};

//: A divisor the host inverts: the high product with floor((2^32 - 1) / value) is the quotient or one under it.
struct Divisor {
  unsigned value, reciprocal;

  __host__ __device__ static constexpr Divisor of(unsigned value) { return {value, ~0u / value}; }

  __host__ __device__ constexpr unsigned quotient(unsigned x) const {
    const auto estimate = static_cast<unsigned>((static_cast<std::uint64_t>(x) * reciprocal) >> 32);
    return estimate + (x - estimate * value >= value);
  }
};

//: A row's solve and where its digits go: its own side's plane and the planes of the read terms tied to it.
struct RowTarget {
  std::uint32_t tied;
  std::uint8_t level, side, code, masked;
};

struct Arguments {
  Maps maps;
  Layout layout;
  RowTarget target[Layout::kMaxRows];
  Planes level[Layout::kMaxLevels];
  const float* route_bias;
  const float* gain_bias;
  __nv_bfloat16* values;
  float* gains;
  std::uint64_t* counts;
  std::uint8_t* density;
  //: The CTAs that join, and the tokens of every sequence and write head.
  std::uint64_t ctas, planes;
  //: A CTA's place: a full head group's CTAs, a full group's heads, the last group's and a sequence's runs.
  Divisor full, group, last, run;
  //: A side and level's row whose count is its density, or its declared byte where it has none.
  std::uint8_t count_row[kSides][Layout::kMaxLevels];
  std::uint8_t declared[kSides][Layout::kMaxLevels];
  std::int8_t gain_slot[kSides];
  std::uint8_t share[Layout::kMaxTiles];
  std::uint8_t spare[Layout::kMaxTiles];  //: a tile's held rows a stage, and those left over
  std::uint16_t aligned[Layout::kMaxLevels];
  int batch, heads, tokens, hidden, channels, terms, levels;
  int run_pairs, long_runs;  //: the pairs of every run, and the runs that take one more
  int routing_columns, stages, spread, ring, blocks, pairs, head_group;
};

template <int Residues>
cudaError_t launch(const Arguments& args, cudaStream_t stream);

}  // namespace fsla::produce::blackwell
