// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fsla {

//: The high product with floor((2^32 - 1) / size) misses the quotient by at most one.
struct RowDivisor {
  unsigned size, reciprocal;

  static constexpr RowDivisor of(unsigned size) { return {size, ~0u / size}; }

  __host__ __device__ constexpr unsigned quotient(unsigned index) const {
    const auto q = static_cast<unsigned>((std::uint64_t{index} * reciprocal) >> 32);
    return q + (index - q * size >= size);
  }
};

}  // namespace fsla
