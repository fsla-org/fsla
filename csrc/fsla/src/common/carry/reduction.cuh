// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Transpose 32 token rows through retired shared storage before reducing channels.
#pragma once

#include "common/atoms/barrier.cuh"
#include "common/atoms/reduce.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"
#include "common/atoms/memory.cuh"
#include "common/static_for.cuh"

namespace fsla::carry {

struct ChannelDrain {
  //: Each vector of four channels is stored and loaded once.
  __host__ __device__ static constexpr unsigned vector(unsigned row, unsigned half) {
    return 2 * row + (half ^ ((row >> 2) & 1));
  }

  template <unsigned Part>
  __device__ static void reduce(const ops::TensorWords32& values, ops::SmemAddr scratch,
                                float* (&out)[2], float scale, unsigned start, unsigned width,
                                unsigned count, unsigned lane, unsigned index) {
    uint4 pending[2][4];
    static_for<4>([&](auto j) {
      static_for<2>([&](auto h) {
        const auto field = [&](unsigned n) {
          return __float_as_uint(__uint_as_float(values.values[j * 8 + h * 4 + n]) * scale);
        };
        ops::store_shared_u128_if(scratch + 16 * vector(index, h),
                                  {field(0), field(1), field(2), field(3)}, true);
      });
      ops::warp_sync();

      static_for<2>([&](auto t) {
        pending[t][j] = ops::load_shared_v4(scratch + 16 * vector(16 * t + index / 2, index % 2));
      });
      ops::warp_sync();
    });
    const auto groups = min(32u, width - start) / 8;
    ops::red_global_add_rows<32 * Part>(out, pending, groups, lane / 2 < count,
                                        16 + lane / 2 < count);
  }
};

}  // namespace fsla::carry
