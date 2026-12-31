// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <optional>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla::carry_backward_plan {

std::vector<std::vector<std::int64_t>> arms();

std::vector<std::int64_t> bytes(std::int64_t device, std::vector<std::int64_t> masked,
                                std::vector<std::int64_t> widths, std::string consumer,
                                std::vector<std::int64_t> descriptor,
                                std::optional<std::int64_t> allowance);

void run(Tensor workspace, Tensor density, std::vector<Tensor> masks,
         std::vector<std::int64_t> slots, std::vector<std::int64_t> widths, std::string consumer,
         std::vector<std::int64_t> descriptor);

}  // namespace fsla::carry_backward_plan
