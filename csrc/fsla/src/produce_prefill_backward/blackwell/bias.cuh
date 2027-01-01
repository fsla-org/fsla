// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/arch_caps.cuh"
#include "common/atoms/memory.cuh"
#include "common/static_for.cuh"
#include "produce_prefill_backward/blackwell/launch.cuh"

namespace fsla::produce_prefill_backward::blackwell {

__device__ __forceinline__ float* bias_output(const Bias& a, unsigned block, unsigned thread,
                                              unsigned threads, std::int64_t at) {
  const unsigned group = a.columns.quotient(block);
  const unsigned local = (block - group * a.columns.size) * threads + thread;
  const unsigned writer = group * threads + a.columns.quotient(local);
  const auto col = at - std::int64_t{writer} * a.columns.size;
  const auto gain_width = a.columns.size - a.route_width;
  return col < a.route_width ? a.route + std::int64_t{writer} * a.route_width + col
                             : a.gain + std::int64_t{writer} * gain_width + (col - a.route_width);
}

__device__ __forceinline__ float bias_sum(const Bias& a, std::int64_t at, unsigned first,
                                          unsigned count) {
  //: @region sum
  constexpr int kChains = 4;
  float sums[kChains]{};
  const unsigned groups = count / kChains;
  const auto stride = static_cast<unsigned>(a.total);
  auto cursor = at + std::int64_t{first} * stride;
  const auto load = [&](unsigned tile) {
    const auto* address = a.partials + (cursor + std::int64_t{tile} * stride);
    return __uint_as_float(ops::load_global_u32(reinterpret_cast<const std::uint32_t*>(address)));
  };
  if (groups) {
    float held[kChains];
    static_for<kChains>([&](auto j) { held[j] = load(j); });
    cursor += std::int64_t{kChains} * stride;
#pragma unroll 1
    for (unsigned next = 1; next < groups; ++next) {
      static_for<kChains>([&](auto j) {
        sums[j] += held[j];
        held[j] = load(j);
      });
      cursor += std::int64_t{kChains} * stride;
    }
    static_for<kChains>([&](auto j) { sums[j] += held[j]; });
  }
  static_for<kChains - 1>([&](auto j) {
    const unsigned tile = groups * kChains + j;
    if (tile < count) sums[j] += load(j);
  });
  return (sums[0] + sums[2]) + (sums[1] + sums[3]);
}

//: One owner per requested column. Accumulate into the destination across panels and segments.
template <int Cc, int Threads>
__device__ __forceinline__ void bias_worker(const Bias& a) {
  //: @region entry
  const auto at = std::int64_t{blockIdx.x} * Threads + threadIdx.x;
  if (at >= a.total) return;
  //: A group of Threads writers occupies exactly columns.size blocks. Only
  //: the in-group column index must fit the 32-bit quotient primitive.
  auto* out = bias_output(a, blockIdx.x, threadIdx.x, Threads, at);
  const float incoming = *out;

  *out = incoming + bias_sum(a, at, 0, a.tiles);
}

template <int Threads>
__device__ __forceinline__ void bias_slice(const Bias& a) {
  const auto at = std::int64_t{blockIdx.x} * Threads + threadIdx.x;
  if (at >= a.total) return;
  const unsigned slice = blockIdx.y;
  const unsigned base = a.tiles / Bias::kSlices;
  const unsigned extra = a.tiles % Bias::kSlices;
  const unsigned first = slice * base + (slice < extra ? slice : extra);
  a.split[std::int64_t{slice} * static_cast<unsigned>(a.total) + at] =
      bias_sum(a, at, first, base + (slice < extra));
}

template <int Threads>
__device__ __forceinline__ void bias_finish(const Bias& a) {
  const auto at = std::int64_t{blockIdx.x} * Threads + threadIdx.x;
  if (at >= a.total) return;
  auto* out = bias_output(a, blockIdx.x, threadIdx.x, Threads, at);
  float sum = *out;
  float partial[Bias::kSlices];
  static_for<Bias::kSlices>(
      [&](auto i) { partial[i] = a.split[std::int64_t{decltype(i)::value} * a.total + at]; });
  static_for<Bias::kSlices>([&](auto i) { sum += partial[i]; });
  *out = sum;
}

}  // namespace fsla::produce_prefill_backward::blackwell
