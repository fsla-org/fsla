// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla::decode {

void run(Tensor out, Tensor state, Tensor joint, Tensor arrivals, std::vector<Tensor> read,
         std::vector<Tensor> write, std::vector<Tensor> read_scale, std::vector<Tensor> write_scale,
         Tensor values, double eps, std::int64_t ctas, std::vector<std::int64_t> descriptor,
         bool dependent);

std::vector<std::vector<std::int64_t>> arms();

}  // namespace fsla::decode
