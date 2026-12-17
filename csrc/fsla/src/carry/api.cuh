// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The compiled carry arms and internal launch (docs/specs/kernels/carry/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla::plan {
struct CarryCall;
}

namespace fsla::carry {

namespace blackwell {
struct Arguments;
}

void run(Tensor num, Tensor den, Tensor workspace, Tensor density, std::vector<Tensor> masks,
         std::vector<std::int64_t> slots, std::vector<Tensor> read, std::vector<Tensor> write,
         Tensor write_factor, Tensor read_factor, Tensor values, std::optional<Tensor> state_in,
         std::optional<Tensor> state_out, std::vector<std::int64_t> descriptor, bool planned);

std::vector<std::vector<std::int64_t>> arms();

void dispatch(const plan::CarryCall& call, const blackwell::Arguments& args, cudaStream_t stream);

}  // namespace fsla::carry
