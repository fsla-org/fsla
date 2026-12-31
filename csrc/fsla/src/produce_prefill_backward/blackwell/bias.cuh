// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/arch_caps.cuh"
#include "common/atoms/memory.cuh"
#include "common/static_for.cuh"
#include "produce_prefill_backward/blackwell/launch.cuh"

namespace fsla::produce_prefill_backward::blackwell {

//: One owner per requested column. Accumulate into the destination across panels and segments.
template <int Cc, int Threads>
__device__ __forceinline__ void bias_worker(const Bias& a) {
  //: @region entry
  const auto at = std::int64_t{blockIdx.x} * Threads + threadIdx.x;
  if (at >= a.total) return;
  //: A group of Threads writers occupies exactly columns.size blocks. Only
  //: the in-group column index must fit the 32-bit quotient primitive.
  const unsigned group = a.columns.quotient(blockIdx.x);
  const unsigned local = (blockIdx.x - group * a.columns.size) * Threads + threadIdx.x;
  const unsigned writer = group * Threads + a.columns.quotient(local);
  const auto col = at - std::int64_t{writer} * a.columns.size;
  const auto gain_width = a.columns.size - a.route_width;
  auto* out = col < a.route_width
                  ? a.route + std::int64_t{writer} * a.route_width + col
                  : a.gain + std::int64_t{writer} * gain_width + (col - a.route_width);
  const float incoming = *out;

  //: @region sum
  constexpr int kChains = 4;
  float sums[kChains]{};
  const unsigned groups = a.tiles / kChains;
  auto cursor = at;
  const auto load = [&](unsigned tile) {
    const auto* address = a.partials + (cursor + tile * a.total);
    return __uint_as_float(ops::load_global_u32(reinterpret_cast<const std::uint32_t*>(address)));
  };
  if (groups) {
    float held[kChains];
    static_for<kChains>([&](auto j) { held[j] = load(j); });
    cursor += kChains * a.total;
#pragma unroll 1
    for (unsigned next = 1; next < groups; ++next) {
      static_for<kChains>([&](auto j) {
        sums[j] += held[j];
        held[j] = load(j);
      });
      cursor += kChains * a.total;
    }
    static_for<kChains>([&](auto j) { sums[j] += held[j]; });
  }
  static_for<kChains - 1>([&](auto j) {
    const unsigned tile = groups * kChains + j;
    if (tile < a.tiles) sums[j] += load(j);
  });
  *out = incoming + ((sums[0] + sums[2]) + (sums[1] + sums[3]));
}

}  // namespace fsla::produce_prefill_backward::blackwell
