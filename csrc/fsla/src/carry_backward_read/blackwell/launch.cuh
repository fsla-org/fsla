// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The ascending grid consumes the planner's writer-strided records.
#pragma once

#include "carry/blackwell/inputs.cuh"
#include "plan/carry_backward.h"

namespace fsla::carry_backward_read::blackwell {

struct Inputs : carry::blackwell::ResidentInputs<plan::BackwardPlan> {
  unsigned logical, digits[plan::kCarryMaxLevels];
  const unsigned* support[plan::kMaxReadTerms][plan::kCarryMaxLevels];
  const float* read_scale[plan::kCarryMaxLevels];
  const float* write_scale[plan::kCarryMaxLevels];
  float* gradient[plan::kCarryMaxLevels];
  const float *dn, *dd;
  float unit;
};

template <int Depth, int Share, int Window>
cudaError_t capacity(unsigned boxes, unsigned slices, unsigned cluster, int* resident);

template <int Depth, int Share, int Window>
cudaError_t launch(const Inputs& args, unsigned boxes, unsigned slices, cudaStream_t stream);

}  // namespace fsla::carry_backward_read::blackwell
