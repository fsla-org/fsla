// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Carry host entry and arm inventory (docs/specs/kernels/carry/blackwell.md).
#pragma once

#include <cstdint>
#include <vector>
#include <optional>
#include "common/torch_seam.cuh"

namespace fsla::plan {
struct CarryCall;
}

namespace fsla::carry {
unsigned cluster_width(const plan::CarryCall& call, std::int64_t writers, int sms);
std::vector<std::vector<std::int64_t>> arms();

void run(Tensor num, Tensor den, Tensor workspace, Tensor density, std::vector<Tensor> masks,
         std::vector<std::int64_t> slots, std::vector<Tensor> read, std::vector<Tensor> write,
         Tensor writer, Tensor reader, Tensor values, std::optional<Tensor> entry,
         std::optional<Tensor> exit, std::vector<std::int64_t> descriptor, bool prepared);
}  // namespace fsla::carry
