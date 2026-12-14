// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Host inspection of the descriptor arms (docs/specs/interface/descriptors.md).
#pragma once

#include <cstdint>
#include <vector>

#include "carry_plan/blackwell/launch.cuh"
#include "plan/prefill_arms.h"

namespace fsla {
struct Card;
}

namespace fsla::carry_plan {

void dispatch(const plan::prefill::Facts& descriptor, const blackwell::Arguments& args,
              const Card& card, cudaStream_t stream);

std::vector<std::vector<std::int64_t>> arms();
}  // namespace fsla::carry_plan
