// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The intra's operands and its launch (docs/specs/kernels/intra/blackwell.md).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "plan/intra_layout.h"

namespace fsla::intra::blackwell {

//: FIXED by the driver's tensor map: its boundary, half its bytes
inline constexpr int kMapAlign = 64;

inline constexpr int kPanelDigits = plan::IntraLayout::kLineBytes;

//: A level's Grams and the upper word of its write descriptor (docs/guides/blackwell/intra.md#the-issuers-order).
struct LevelPlan {
  std::uint32_t steps, before, lines, upper;
};

//: A slice's place in a group, in the issuer's order: `swapped` is the first past those that stay.
struct SlicePlace {
  int term, level, step;
};

//: Each level has contiguous u8 rows, one read plane per term and one write plane per head.
struct Arguments {
  alignas(kMapAlign) std::uint8_t values_map[2 * kMapAlign];
  const std::uint8_t* write[plan::IntraLayout::kMaxLevels];
  const std::uint8_t* read[plan::IntraLayout::kMaxLevels];
  const float* write_factor;
  const float* read_factor;
  const __nv_bfloat16* values;
  float* num;
  float* den;
  int tokens, channels, read_terms, heads, levels;
  float unit;
  int widths[plan::IntraLayout::kMaxLevels];
  plan::IntraFit fit;
  LevelPlan level[plan::IntraLayout::kMaxLevels];
  SlicePlace swapped;
  alignas(kMapAlign) std::uint8_t write_map[plan::IntraLayout::kMaxLevels][2 * kMapAlign];
};

template <int Channels, int Depth, int Widest, int Window, int Stamp>
cudaError_t launch(const Arguments& args, std::int64_t batch, bool dependent, cudaStream_t stream);

}  // namespace fsla::intra::blackwell
