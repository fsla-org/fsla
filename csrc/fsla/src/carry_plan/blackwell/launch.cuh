// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Planning operands and launch (docs/specs/kernels/carry_plan/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "plan/carry_plan.h"

namespace fsla::carry_plan::blackwell {

struct Mask {
  const std::uint32_t* words;
  std::uint32_t digit_base;
};

struct Arguments {
  plan::CarryPlan* record;
  std::uint32_t* ranges;
  const std::uint8_t* density;
  Mask masks[plan::kCarryMaxGroup + 1][plan::kCarryMaxLevels];
  int widths[plan::kCarryMaxLevels], order[plan::kCarryMaxLevels];
  int group, channels, heads, tokens;
  std::int64_t mask_words;
};

template <int Depth, int Share, int Window, int Stamp>
void launch(const Arguments& args, int sms, cudaStream_t stream);

}  // namespace fsla::carry_plan::blackwell
