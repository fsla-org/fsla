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

//: The CTAs of a carry cluster as a power of two, for a call of this many write batch-heads on a
//: device of this many SMs: the planner and the carry's launch take the same answer.
int cluster_bits(const plan::CarryCall& call, std::int64_t heads, int sms);

void dispatch(const plan::CarryCall& call, const blackwell::Arguments& args, int cluster_bits,
              bool dependent, cudaStream_t stream);

}  // namespace fsla::carry
