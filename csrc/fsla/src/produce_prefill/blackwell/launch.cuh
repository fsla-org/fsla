// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// What a producer launch hands its CTAs (docs/specs/kernels/producer/blackwell.md).
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "plan/produce_layout.h"
#include "common/produce/routing.cuh"

namespace fsla::produce_prefill::blackwell {

using Layout = plan::ProduceLayout;

//: FIXED by the boxes a weight run is copied in: 8 << k of its lines, k below 6, the largest a whole tile.
inline constexpr int kBoxes = plan::ProduceLayout::kBoxes;
using produce::Divisor;
using produce::kSoftmax;
using produce::kEntmax15;
using produce::kSparsemax;
using produce::RowTarget;
//: FIXED by the sides a head has: its write and its read terms.
inline constexpr int kSides = 1 + Layout::kMaxTerms;
inline constexpr std::uint8_t kNoCount = 255;

//: The operands' tensor maps: the hidden states by token block, a weights tensor by 8 << k columns.
struct Maps {
  CUtensorMap hidden;
  CUtensorMap weights[2 * kBoxes];
};

struct Planes {
  std::uint8_t* digits[2];
  float* scale[2];
  std::uint32_t* mask[2];
  std::int8_t* lo[2];
};

struct Arguments {
  Maps maps;
  Layout layout;
  bool partial[Layout::kMaxTiles];
  RowTarget target[Layout::kMaxRows];
  Planes level[Layout::kMaxLevels];
  const float* route_bias;
  const float* gain_bias;
  __nv_bfloat16* values;
  float *gains, *maxima;
  std::uint64_t* counts;
  std::uint8_t* density;
  std::uint64_t ctas;
  //: A CTA's place: a full head group's CTAs, a full group's heads, the last group's and a sequence's runs.
  Divisor full, group, last, run;
  //: A side and level's row whose count is its density, or its declared byte where it has none.
  std::uint8_t count_row[kSides][Layout::kMaxLevels];
  std::uint8_t declared[kSides][Layout::kMaxLevels];
  std::int8_t gain_slot[kSides], maximum_slot[kSides];
  int maximum_count;
  std::uint16_t aligned[Layout::kMaxLevels];
  int batch, heads, tokens, hidden, channels, terms, levels;
  int input_tokens;  //: The hidden map ends here. The output stride can extend to the tile boundary.
  int run_pairs, long_runs;  //: the pairs of every run, and the runs that take one more
  int routing_columns, stages, ring, blocks, pairs, head_group;

  __device__ std::uint64_t* writer_counts(unsigned writer) const {
    return counts + std::uint64_t{writer} * (layout.rows + 1);
  }
};

template <int Residues>
cudaError_t launch_arm(const Arguments& args, unsigned blocks, cudaStream_t stream);

}  // namespace fsla::produce_prefill::blackwell
