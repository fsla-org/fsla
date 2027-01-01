// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Transfer explicit rows or consecutive rectangles into a digit landing.
#pragma once

#include "common/carry/projection.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"

namespace fsla::carry {

//: One physical tensor map and raw address per product level. Only the
//: last level can need a wider gather stride. Each new band supplies X.
template <int Levels>
struct DigitTransfer {
  const CUtensorMap* handle[Levels];
  unsigned raw[Levels], leading_stride, group_bytes;

  __host__ __device__ static constexpr unsigned group_stride(unsigned bytes) {
    return 4 * (bytes < 32 ? 32 : bytes);
  }

  __host__ __device__ static constexpr unsigned groups_for(unsigned count) {
    return (count + 3) >> 2;
  }

  template <unsigned Rows>
  __device__ void bind(const DigitProjection<Levels, Rows>& projection, const DigitMaps& maps,
                       bool identity) {
    const auto* table = ops::pin_address(maps.slots);
    group_bytes = ops::taken_here(4 * projection.bytes);
    static_for<Levels>([&](auto i) {
      const auto& src = projection.source[i];
      const auto index = ops::taken_here(src.gather + unsigned(identity) * DigitMaps::kWidths);
      handle[i] = ops::pin_address(table + index);
      raw[i] = ops::taken_here(src.raw);
      if constexpr (i == Levels - 1)
        leading_stride = ops::taken_here(group_stride(src.panel.bytes));
    });
  }

  //: @region digit_transfer
  __device__ void start(const unsigned (&x)[Levels], unsigned count, bool identity, unsigned first,
                        ops::SmemAddr coordinates, ops::SmemAddr bar, unsigned offset = 0) const {
    const auto groups = groups_for(count);
    ops::mbar_expect_bytes(bar, {groups * group_bytes});
    if (identity) {
      static_for<Levels>(
          [&](auto i) { ops::stage_box_2d(raw[i] + offset, handle[i], x[i], first, bar); });
    } else {
#pragma unroll 1
      for (unsigned g = 0; g < groups; ++g) {
        //: Form the landing addresses while the coordinate load is in flight.
        const auto ids = ops::load_shared_v4(coordinates + 16 * g);
        const auto j = ops::taken_here(g);
        static_for<Levels>([&](auto i) {
          const auto stride = i == Levels - 1 ? leading_stride : group_stride(16);
          ops::stage_four_rows(raw[i] + offset + j * stride, handle[i], x[i] & 255u, ids, bar);
        });
      }
    }
  }
};

}  // namespace fsla::carry
