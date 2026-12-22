// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The cooperative planner entry and compiled arms (docs/specs/kernels/carry_plan/blackwell.md).
#pragma once

#include <cstdint>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla::plan {
struct CarryCall;
}

namespace fsla::carry_plan {

namespace blackwell {
struct Arguments;
}

blackwell::Arguments prepare(const plan::CarryCall& call, int device, std::int64_t writers,
                             Tensor& workspace, const Tensor& density,
                             const std::vector<Tensor>& masks,
                             const std::vector<std::int64_t>& slots,
                             const std::vector<std::int64_t>& widths, int cluster_bits);

void dispatch(const plan::CarryCall& call, const blackwell::Arguments& args, int sms,
              cudaStream_t stream);

void run(Tensor workspace, Tensor density, std::vector<Tensor> masks,
         std::vector<std::int64_t> slots, std::vector<std::int64_t> widths,
         std::int64_t batch_terms, std::int64_t writers, std::int64_t tokens, std::int64_t channels,
         std::vector<std::int64_t> descriptor);

std::vector<std::vector<std::int64_t>> arms();

}  // namespace fsla::carry_plan
