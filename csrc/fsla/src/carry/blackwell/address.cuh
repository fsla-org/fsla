// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The three mixed-radix orders of a box (docs/guides/blackwell/carry.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/warp.cuh"
#include "common/static_for.cuh"
#include "plan/carry_plan.h"

namespace fsla::carry::blackwell {

using Digits = std::uint32_t;

__host__ __device__ constexpr unsigned digit(Digits values, int level) {
  return (values >> (level * 8)) & 255u;
}

__host__ __device__ constexpr unsigned bits(unsigned width) {
#ifdef __CUDA_ARCH__
  return ops::last_set(width);
#else
  return 31 - __builtin_clz(width);
#endif
}

//: The high product with floor((2^32-1)/heads) undershoots the quotient by at most one.
struct BatchStride {
  unsigned heads, reciprocal;

  __host__ __device__ constexpr unsigned first(unsigned head, unsigned tokens) const {
    const auto estimate =
        static_cast<unsigned>((static_cast<std::uint64_t>(head) * reciprocal) >> 32);
    const unsigned local = head - estimate * heads;
    const unsigned at = head - (local < heads ? local : local - heads);
    return at * (tokens - 1) + head;
  }
};

//: Fixed per launch. Each level needs at most eight bits. Only the total can reach 32.
struct Grid {
  Digits widths, stored;
  unsigned total, volume, slice_bits;

  template <class Call>
  static Grid from(const Call& call) {
    Grid result{};
    for (int rank = 0; rank < call.arm.levels; ++rank) {
      const int shift = call.order[rank] * 8;
      const unsigned width = bits(call.widths[call.order[rank]]);
      result.widths |= width << shift;
      result.stored |= result.total << shift;
      result.total += width;
    }
    result.volume = bits(call.volume());
    result.slice_bits = bits(call.slices());
    return result;
  }
};

template <int Depth>
struct Box {
  unsigned head, slice;
  Digits origin, mask, fold, read;
  unsigned skew_mask;

  __host__ __device__ static Box at(Grid grid, const plan::CarryPlan& plan, unsigned block) {
    Box result{};
    unsigned number = block >> grid.slice_bits;
    result.head = number >> (grid.total - grid.volume);
    result.slice = block & ((1u << grid.slice_bits) - 1);
    Digits exponents = 0;
    static_for<Depth>([&](auto level) {
      const unsigned extent = plan.box[level];
      exponents |= bits(extent) << (8 * level);
      result.mask |= (extent - 1) << (8 * level);
    });

    unsigned f = 0, r = 0;
    static_for<Depth>([&](auto rank) {
      const int write = plan.fold.order[rank];
      const int query = plan.read.order[rank];
      const unsigned local = digit(exponents, write);
      const unsigned high = digit(grid.widths, write) - local;
      result.origin |= ((number & ((1u << high) - 1)) << local) << (8 * write);
      number >>= high;
      result.fold |= f << (8 * write);
      result.read |= r << (8 * query);
      f += local;
      r += digit(exponents, query);
    });
    result.skew_mask = plan.fold.order[0] == plan.read.order[0] ? 0 : 7;
    return result;
  }

  __host__ __device__ Digits local(unsigned row, Digits order) const {
    Digits value = 0;
    static_for<Depth>([&](auto level) {
      value |= ((row >> digit(order, level)) & digit(mask, level)) << (8 * level);
    });
    return value;
  }

  __host__ __device__ static unsigned flatten(Digits values, Digits order) {
    unsigned row = 0;
    static_for<Depth>([&](auto level) { row |= digit(values, level) << digit(order, level); });
    return row;
  }

  __host__ __device__ unsigned image_row(unsigned row) const {
    return flatten(local(row, fold), read);
  }

  __host__ __device__ unsigned in_head(Grid grid, unsigned row) const {
    return flatten(origin | local(row, fold), grid.stored);
  }
};

}  // namespace fsla::carry::blackwell
