// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Prefill and decode normalize a joint row with finite nonnegative mass (docs/specs/kernels/intra.md#readout).
#pragma once

#include <cstdint>

#include "common/atoms/math.cuh"

namespace fsla {

__device__ __forceinline__ float joint_inverse(float mass, float eps) {
  return ops::rcp_rn_positive(mass + eps);
}

__device__ __forceinline__ std::uint32_t joint_quotients(float n0, float n1, float inverse) {
  return ops::pack_bf16x2(n0 * inverse, n1 * inverse);
}

}  // namespace fsla
