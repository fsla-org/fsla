// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A rank retains its tensor rows through transfer, expansion and drain.
#pragma once

#include "carry/blackwell/image.cuh"
#include "common/carry/read_band.cuh"
#include "common/carry/reduction.cuh"

namespace fsla::carry::blackwell {

struct ReadDrain {
  //: Drain one 32-channel part at a time. The preceding part retires
  //: before the next capture can reuse its registers and transpose scratch.
  //: @region read_reduction
  template <unsigned Parts>
  __device__ static void run(const ScheduleInputs& args, unsigned partial, ops::SmemAddr scratch,
                             unsigned slice, unsigned lane, ReadRows rows, unsigned row,
                             float scale, ops::SmemAddr gate) {
    const unsigned width = args.writers.channels;
    const auto token = row + (lane < rows.count ? rows.id : 0);
    const auto index = ops::taken_here(lane);
    const unsigned first = 32 * Parts * slice;
    float* out[2];
    static_for<2>([&](auto t) {
      const auto target = ops::lane_broadcast(token, 16 * t + lane / 2);
      out[t] =
          ops::pin_address(args.numerator + std::uint64_t(target) * width + first + 4 * (lane % 2));
    });
    static_for<Parts>([&](auto part) {
      const auto values = ops::read_tensor_words({partial + 32 * part});
      const bool denominator = !slice && !part;
      ops::TensorOctet mass{};
      if (denominator) mass = ops::read_tensor_octet({partial + 32 * Parts});
      ops::tensor_reads_done();
      ops::before_tensor_handoff();
      if constexpr (Parts > 1) {
        if (gate && part + 1 == Parts) StripeTurn::release(gate, lane);
      }
      const unsigned start = first + 32 * part;
      if (start >= width) return;
      if (denominator)
        ops::red_global_add_f32_if(args.denominator + token, mass.values[0] * scale,
                                   lane < rows.count);
      ChannelDrain::reduce<decltype(part)::value>(values, scratch, out, scale, start, width,
                                                  rows.count, lane, index);
    });
  }
};
}  // namespace fsla::carry::blackwell
