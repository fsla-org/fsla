// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla::readout_backward {

void run(Tensor num, Tensor den, Tensor dy, Tensor dn, Tensor dd, double eps,
         std::vector<std::int64_t> descriptor);

}  // namespace fsla::readout_backward
