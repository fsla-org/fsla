// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla::produce_prefill_backward {

std::vector<std::vector<std::int64_t>> arms();

//: A minimum query with valid geometry beyond the launch's limits returns no extent.
std::vector<std::int64_t> bytes(std::int64_t device, std::vector<std::int64_t> widths,
                                std::vector<std::int64_t> codes,
                                std::vector<std::int64_t> gain_slots,
                                std::vector<std::int64_t> descriptor,
                                std::optional<std::int64_t> allowance);

void run(Tensor x, Tensor route_W, std::optional<Tensor> route_bias, Tensor gain_bias, Tensor v_W,
         std::vector<Tensor> read, std::vector<Tensor> write, std::vector<Tensor> read_scale,
         std::vector<Tensor> write_scale, std::vector<Tensor> masks,
         std::vector<std::int64_t> slots, std::vector<Tensor> read_lo, std::vector<Tensor> write_lo,
         Tensor gains, Tensor maxima, std::vector<Tensor> d_read, std::vector<Tensor> d_write,
         Tensor d_values, std::optional<Tensor> dx, std::optional<Tensor> d_route_W,
         std::optional<Tensor> d_route_bias, std::optional<Tensor> d_gain_bias,
         std::optional<Tensor> d_v_W, std::vector<std::int64_t> widths,
         std::vector<std::int64_t> codes, std::vector<std::int64_t> gain_slots, Tensor scratch,
         std::vector<std::int64_t> descriptor);

}  // namespace fsla::produce_prefill_backward
