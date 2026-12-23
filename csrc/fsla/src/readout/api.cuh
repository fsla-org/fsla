// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla::readout {

void run(Tensor num, Tensor den, Tensor y, double eps, std::vector<std::int64_t> descriptor);

std::vector<std::vector<std::int64_t>> arms();

}  // namespace fsla::readout
