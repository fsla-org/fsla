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
  std::uint32_t* output;
  std::uint64_t writer_words;
};

struct Arguments {
  plan::CarryPlan* records;
  const std::uint8_t* density;
  Mask masks[plan::kMaxReadTerms + 1][plan::kCarryMaxLevels];
  int widths[plan::kCarryMaxLevels], order[plan::kCarryMaxLevels];
  int read_terms, channels;
  unsigned cluster, writers, token_words;
  int slots[(plan::kMaxReadTerms + 1) * plan::kCarryMaxLevels];
  int planes;
  std::int64_t largest_writer_words;
};

//: Check the arm's residency at the dispatch boundary before forming a cooperative grid.
dim3 cooperative_grid(const Arguments& args, int sms, int resident, int words);

template <int Depth, int Share, int Window, int Stamp>
cudaError_t launch(const Arguments& args, int sms, cudaStream_t stream);

}  // namespace fsla::carry_plan::blackwell
