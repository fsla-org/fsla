// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla::carry_backward_write {

std::vector<std::vector<std::int64_t>> arms();

std::vector<std::int64_t> bytes(std::int64_t device, std::vector<std::int64_t> masked,
                                std::vector<std::int64_t> widths,
                                std::vector<std::int64_t> descriptor,
                                std::optional<std::int64_t> allowance);

void run(std::vector<Tensor> read, std::vector<Tensor> write, std::vector<Tensor> read_scale,
         std::vector<Tensor> write_scale, std::vector<Tensor> masks,
         std::vector<std::int64_t> slots, std::vector<std::int64_t> widths, Tensor density,
         Tensor values, Tensor dn, Tensor dd, std::vector<Tensor> d_write, Tensor d_values,
         std::optional<Tensor> adjoint, Tensor workspace, Tensor scratch,
         std::vector<std::int64_t> descriptor);

}  // namespace fsla::carry_backward_write
