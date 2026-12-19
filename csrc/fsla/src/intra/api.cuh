// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The compiled intra arms and internal launch (docs/specs/kernels/intra/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace fsla::plan {
struct IntraArm;
}

namespace fsla::intra {

namespace blackwell {
struct Arguments;
}

std::vector<std::vector<std::int64_t>> arms();

void dispatch(const plan::IntraArm& arm, const blackwell::Arguments& args, std::int64_t blocks,
              cudaStream_t stream);

}  // namespace fsla::intra
