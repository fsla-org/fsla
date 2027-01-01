// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The supplier drains its own quarter after the final input commit.
#pragma once

#include "common/carry/image.cuh"
#include "common/carry/read_band.cuh"
#include "common/atoms/reduce.cuh"

namespace fsla::carry::blackwell {

struct ReadDrain {
  //: Sixteen rows per visit. The upper half warp takes the next four
  //: channels of each row, giving every lane one aligned FP32 vector.
  __host__ __device__ static constexpr unsigned token(unsigned half, unsigned lane) {
    return 16 * half + (lane & 15);
  }

  __host__ __device__ static constexpr unsigned column(unsigned group, unsigned lane) {
    return 8 * group + 4 * (lane >> 4);
  }

  __host__ __device__ static constexpr unsigned vectors(unsigned first, unsigned width,
                                                        unsigned share) {
    if (first >= width) return 0;
    return (width - first >= share ? share : width - first) / 8;
  }

  struct Binding {
    float *numerator, *denominator;
    const unsigned* products;
    unsigned first, width, partial, release, groups;
  };

  template <unsigned Share>
  __device__ static Binding bind(const ScheduleInputs& args, unsigned partial, unsigned slice,
                                 unsigned lane, ops::SmemAddr release) {
    const unsigned first = ops::warp_uniform(slice * Share);
    const auto width = unsigned(ops::warp_uniform(args.writers.channels));
    return {ops::pin_address(args.numerator + first + column(0, lane)),
            ops::pin_address(args.denominator),
            ops::pin_address(reinterpret_cast<const unsigned*>(args.reader_products)),
            first,
            width,
            unsigned(ops::warp_uniform(partial)),
            unsigned(ops::warp_uniform(release)),
            ops::taken_here(vectors(first, width, Share))};
  }

  template <unsigned Share, bool Joint = true>
  __device__ static void run(const Binding& shape, unsigned lane, ReadRows rows, unsigned row,
                             float scale) {
    const unsigned width = shape.width, first = shape.first, released = shape.release;
    const auto base = row + (Joint && lane < rows.count ? rows.id : 0u);
    const unsigned blocks = (rows.count + 15) >> 4;
    if (!blocks) {
      ops::before_tensor_handoff();
      resource::Credit::release(released, lane == 0);
      return;
    }
#pragma unroll 1
    for (unsigned half = 0; half < blocks; ++half) {
      const unsigned index = token(half, lane);
      const auto output = ops::lane_broadcast(base, index);
      const auto product =
          Joint ? __uint_as_float(ops::lane_broadcast(__float_as_uint(scale), index)) : 1.0f;
      auto* ptr = ops::pin_address(shape.numerator + std::uint64_t(output) * width);
      const ops::TensorAddress tensor{shape.partial + (half << 20)};
      ops::TensorQuartet mass{};
      if (Joint && !first) mass = ops::read_tensor_rows(tensor + Share);
      constexpr unsigned groups = Share / 8;
      ops::TensorQuartet values[groups];
      static_for<groups>([&](auto j) { values[j] = ops::read_tensor_rows(tensor + 8 * j); });
      ops::tensor_reads_done();
      if (half + 1 == blocks) {
        ops::before_tensor_handoff();
        resource::Credit::release(released, lane == 0);
      }
      if constexpr (Joint)
        ops::red_global_add_f32_if(shape.denominator + output, mass.values[0] * product,
                                   !first && lane < 16 && index < rows.count);
      const unsigned active = index < rows.count ? shape.groups : 0u;
      float scaled[4 * groups];
      static_for<groups>([&](auto j) {
        static_for<4>([&](auto k) { scaled[4 * j + k] = values[j].values[k] * product; });
      });
      ops::red_global_add_segment<groups>(ptr, scaled, active);
    }
  }
};

}  // namespace fsla::carry::blackwell
