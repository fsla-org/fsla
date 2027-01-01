// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Inputs shared by standalone planning and the dependent scans.
#pragma once

#include "carry_plan/blackwell/launch.cuh"
#include "plan/carry_backward.h"

namespace fsla::carry_backward_plan::blackwell {

struct Arguments {
  carry_plan::blackwell::Arguments source;
  plan::BackwardPlan* records;
  std::uint32_t* support[(plan::kMaxReadTerms + 1) * plan::kCarryMaxLevels];
  unsigned logical, capacity;
  float mean_rows;
  bool reverse;
};

template <int Depth, int Share, int Window>
cudaError_t launch(const Arguments& args, int sms, cudaStream_t stream);

}  // namespace fsla::carry_backward_plan::blackwell
