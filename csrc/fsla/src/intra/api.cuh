// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The intra's entry, its compiled arms and its launch (docs/specs/kernels/intra/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla::plan {
struct IntraArm;
}

namespace fsla::intra {

namespace blackwell {
struct Arguments;
}

void run(Tensor num, Tensor den, std::vector<Tensor> read, std::vector<Tensor> write,
         Tensor write_factor, Tensor read_factor, Tensor values,
         std::vector<std::int64_t> descriptor, bool dependent);

std::vector<std::vector<std::int64_t>> arms();

void dispatch(const plan::IntraArm& arm, const blackwell::Arguments& args, std::int64_t planes,
              bool dependent, cudaStream_t stream);

}  // namespace fsla::intra
