// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Each scan grid consumes the planner's writer-strided records.
#pragma once

#include "carry/blackwell/inputs.cuh"
#include "plan/carry_backward.h"

namespace fsla::carry::pullback {

struct Inputs : carry::blackwell::ResidentInputs<plan::BackwardPlan> {
  unsigned logical, digits[plan::kCarryMaxLevels];
  const unsigned* support[plan::kMaxReadTerms][plan::kCarryMaxLevels];
  const float* read_scale[plan::kCarryMaxLevels];
  const float* write_scale[plan::kCarryMaxLevels];
  float* gradient[plan::kCarryMaxLevels];
  const float *dn, *dd;
  float unit;
};

struct ReverseInputs : Inputs {
  float *adjoint, *d_values;
};

}  // namespace fsla::carry::pullback
