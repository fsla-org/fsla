// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The compiled producer arms and their launch (docs/specs/kernels/producer/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla::produce_prefill {

void run(Tensor x, Tensor route_W, std::optional<Tensor> route_bias, Tensor gain_bias, Tensor v_W,
         std::vector<Tensor> digits, std::vector<Tensor> scales, std::vector<Tensor> masks,
         Tensor values, Tensor density, Tensor counts, std::vector<Tensor> lo,
         std::optional<Tensor> gains, std::optional<Tensor> maxima,
         std::vector<std::int64_t> widths, std::vector<std::int64_t> codes,
         std::vector<std::int64_t> gain_slots, std::vector<std::int64_t> descriptor);

std::vector<std::vector<std::int64_t>> arms();

}  // namespace fsla::produce_prefill
