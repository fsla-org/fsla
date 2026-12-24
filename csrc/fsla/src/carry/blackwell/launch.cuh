// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The carry consumes the plan from the preceding launch (docs/specs/kernels/carry/blackwell.md).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "carry/blackwell/address.cuh"
#include "plan/carry_plan.h"

namespace fsla::carry::blackwell {

struct Routes {
  const std::uint8_t* digits[plan::kCarryMaxLevels];
  const std::uint32_t* masks[plan::kCarryMaxLevels];
  const std::uint32_t* ranges[plan::kCarryMaxLevels];
};

struct Arguments {
  const plan::CarryPlan* record;
  Routes write, read[plan::kMaxReadTerms];
  const float* write_factor;
  const float* read_factor;
  const __nv_bfloat16* values;
  const std::uint8_t* state_in;
  std::uint8_t* state_out;
  float* num;
  float* den;
  int tokens, channels, read_terms, heads;
  BatchStride batch;
  float unit;
  Grid grid;
  unsigned tile_bytes[plan::kCarryMaxLevels];
};

template <int Depth, int Share, int Window, int Stamp>
cudaError_t launch(const Arguments& args, std::int64_t blocks, int cluster, bool dependent,
                   cudaStream_t stream);

//: The clusters of a size the device holds at once, by the driver's own count.
template <int Depth, int Share, int Window, int Stamp>
int resident_clusters(int cluster);

}  // namespace fsla::carry::blackwell
