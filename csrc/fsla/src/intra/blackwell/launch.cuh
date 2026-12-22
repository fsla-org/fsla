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

//: A level's rows are tile-major u8; a read plane is a head's term; `unit` the read digits'. The launch fills `fit`.
//: A level's Grams as the launch forms them once (docs/guides/blackwell/intra.md#the-issuers-order).
struct LevelPlan {
  std::uint32_t steps, before, lines, narrow;
};

//: A slice's place in a group, in the issuer's order: `swapped` is the first past those that stay.
struct SlicePlace {
  int term, level, step;
};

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
};

template <int Channels, int Depth, int Widest, int Window, int Stamp>
cudaError_t launch(const Arguments& args, std::int64_t batch, bool dependent, cudaStream_t stream);

}  // namespace fsla::intra::blackwell
