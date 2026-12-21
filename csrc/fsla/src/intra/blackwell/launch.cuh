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
  static constexpr std::uint32_t kOpens = 1, kCloses = 2, kNarrow = 4, kSecond = 8, kEnds = 16;
  std::uint32_t steps, before, lines, edges;
};

//: FIXED by the prefill descriptor schema: a level's width is a power of two, its widest 1, 2, 4 or 8 steps
inline constexpr int kStepPowers = 4;
static_assert(1 << (kStepPowers - 1) == plan::IntraLayout::kMaxSteps);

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
  int step_power;
};

template <int Channels, int Window, int Stamp>
cudaError_t launch(const Arguments& args, std::int64_t batch, bool dependent, cudaStream_t stream);

}  // namespace fsla::intra::blackwell
