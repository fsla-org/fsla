// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla::readout_backward {

std::vector<std::vector<std::int64_t>> arms();

std::vector<std::int64_t> bytes(std::int64_t device, std::vector<std::int64_t> descriptor,
                                std::optional<std::int64_t> allowance);

void run(Tensor num, Tensor den, Tensor dy, Tensor dn, Tensor dd, std::optional<Tensor> r,
         double eps, Tensor scratch, std::vector<std::int64_t> descriptor);

}  // namespace fsla::readout_backward
