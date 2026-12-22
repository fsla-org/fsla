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

//: A leaf's place in the image of the CTA that reads it.
struct Target {
  unsigned reader, row;
};

//: Three nested boxes: the cluster's, this CTA's fold box and its read box. A cluster's CTAs are
//: consecutive blocks, so a block is its rank in the cluster, then its slice, then the cluster.
//: The fold boxes cut the cluster box in fold order and the read boxes cut it in read order; the
//: CTA of rank r reads read box r. With one CTA a cluster the three boxes are one.
template <int Depth>
struct Box {
  unsigned head, slice, rank;
  Digits origin, mask, fold, read;
  Digits region, strip, strip_bits, reader;
  unsigned skew_mask, skew_shift;

  //: The CTAs of a cluster: its box's leaves over a fold box's.
  __host__ __device__ static unsigned members(const plan::CarryPlan& plan) {
    unsigned shift = 0;
    static_for<Depth>(
        [&](auto level) { shift += bits(plan.cluster[level]) - bits(plan.box[level]); });
    return 1u << shift;
  }

  __host__ __device__ static Box at(Grid grid, const plan::CarryPlan& plan, unsigned block) {
    Box result{};
    Digits exponents = 0, spans = 0;
    unsigned members = 0;
    static_for<Depth>([&](auto level) {
      const unsigned extent = plan.box[level];
      exponents |= bits(extent) << (8 * level);
      spans |= bits(plan.cluster[level]) << (8 * level);
      result.mask |= (extent - 1) << (8 * level);
      result.region |= (plan.cluster[level] - 1u) << (8 * level);
      result.strip |= (plan.read_box[level] - 1u) << (8 * level);
      result.strip_bits |= bits(plan.read_box[level]) << (8 * level);
      members += bits(plan.cluster[level]) - bits(extent);
    });
    result.rank = block & ((1u << members) - 1);
    result.slice = (block >> members) & ((1u << grid.slice_bits) - 1);
    unsigned number = block >> (members + grid.slice_bits);
    result.head = number >> (grid.total - grid.volume - members);

    unsigned place = result.rank;
    unsigned f = 0, r = 0, s = 0;
    static_for<Depth>([&](auto rank) {
      const int write = plan.fold.order[rank];
      const int query = plan.read.order[rank];
      const unsigned local = digit(exponents, write);
      const unsigned inside = digit(spans, write) - local;
      const unsigned high = digit(grid.widths, write) - digit(spans, write);
      const unsigned outer = (number & ((1u << high) - 1)) << digit(spans, write);
      result.origin |= (outer | ((place & ((1u << inside) - 1)) << local)) << (8 * write);
      number >>= high;
      place >>= inside;
      result.fold |= f << (8 * write);
      result.read |= r << (8 * query);
      result.reader |= s << (8 * query);
      f += local;
      r += digit(result.strip_bits, query);
      s += digit(spans, query) - digit(result.strip_bits, query);
    });
    result.skew_mask = plan.fold.order[0] == plan.read.order[0] ? 0 : 7;
    result.skew_shift = digit(result.read, plan.fold.order[0]);
    return result;
  }

  //: The leaf at a fold row: which CTA of the cluster reads it, and its row in that CTA's image.
  __host__ __device__ Target target(unsigned row) const {
    Target result{};
    static_for<Depth>([&](auto level) {
      const unsigned inside = (digit(origin, level) & digit(region, level))
                              | ((row >> digit(fold, level)) & digit(mask, level));
      result.reader |= (inside >> digit(strip_bits, level)) << digit(reader, level);
      result.row |= (inside & digit(strip, level)) << digit(read, level);
    });
    return result;
  }

  //: An image run's lines are offset by the low bits of its place on the fold's batch level.
  __host__ __device__ constexpr unsigned skew(unsigned image_row) const {
    return (image_row >> skew_shift) & skew_mask;
  }

  //: This CTA's read box as a box of its own, for the read side's lists and coefficients.
  __host__ __device__ Box read_view() const {
    Box view = *this;
    view.origin = 0;
    static_for<Depth>([&](auto level) {
      const unsigned outer = digit(origin, level) & ~digit(region, level) & 255u;
      const unsigned count = digit(region, level) >> digit(strip_bits, level);
      const unsigned inside = ((rank >> digit(reader, level)) & count) << digit(strip_bits, level);
      view.origin |= (outer | inside) << (8 * level);
    });
    view.mask = strip;
    view.fold = read;
    return view;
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

  __host__ __device__ unsigned in_head(Grid grid, unsigned row) const {
    return flatten(origin | local(row, fold), grid.stored);
  }
};

}  // namespace fsla::carry::blackwell
