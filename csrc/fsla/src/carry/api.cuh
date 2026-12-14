// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The compiled carry arms and internal launch (docs/specs/kernels/carry/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace fsla::plan {
struct CarryCall;
}

namespace fsla::carry {

namespace blackwell {
struct Arguments;
}

std::vector<std::vector<std::int64_t>> arms();

void dispatch(const plan::CarryCall& call, const blackwell::Arguments& args, cudaStream_t stream);

}  // namespace fsla::carry
