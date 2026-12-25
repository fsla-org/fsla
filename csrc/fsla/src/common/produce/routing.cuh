// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include "plan/produce_geometry.h"

namespace fsla::produce {

//: FIXED by the registry's solve codes (fsla/ops/produce.py).
inline constexpr int kSoftmax = 0, kEntmax15 = 1, kSparsemax = 2;

//: A divisor the host inverts: the high product with floor((2^32 - 1) / value) is the quotient or one under it.
struct Divisor {
  unsigned value, reciprocal;

  __host__ __device__ static constexpr Divisor of(unsigned value) { return {value, ~0u / value}; }

  __host__ __device__ constexpr unsigned quotient(unsigned x) const {
    const auto estimate = static_cast<unsigned>((static_cast<std::uint64_t>(x) * reciprocal) >> 32);
    return estimate + (x - estimate * value >= value);
  }
};

struct RowTarget {
  std::uint32_t tied;
  std::uint8_t level, side, code, masked;
};

}  // namespace fsla::produce
