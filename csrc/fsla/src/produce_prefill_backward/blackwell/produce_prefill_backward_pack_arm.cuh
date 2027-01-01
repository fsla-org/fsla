// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>

#include "common/atoms/math.cuh"
#include "common/stamp_rows.cuh"
#include "common/static_for.cuh"
#include "produce_prefill_backward/blackwell/launch.cuh"

namespace fsla::produce_prefill_backward::blackwell {

//: FIXED by the four row loads issued before the first conversion.
inline constexpr unsigned kPackRows = 4;

//: Each CTA owns a rectangle of value pairs and physical token rows.
template <int Cc, int Threads>
__global__ __launch_bounds__(Threads) void pack_kernel(const __grid_constant__ Pack a) {
  //: @region convert
  const unsigned row = (blockIdx.z * gridDim.y + blockIdx.y) * kPackRows;
  const unsigned column = (blockIdx.x * Threads + threadIdx.x) * 2;
  if (row >= a.rows || column >= a.pitch) return;
  auto* destination = a.dst + std::int64_t{row} * a.pitch + column;
  const bool live = column < a.values;
  const auto* source = a.src + std::int64_t{a.first + row} * a.values + (live ? column : 0);
  float lo[kPackRows]{}, hi[kPackRows]{};
  if (live) {
    static_for<kPackRows>([&](auto i) {
      const auto offset = std::int64_t{i} * a.values;
      lo[i] = source[offset];
      hi[i] = source[offset + 1];
    });
  }
  static_for<kPackRows>([&](auto i) {
    auto* pair = reinterpret_cast<std::uint32_t*>(destination + std::int64_t{i} * a.pitch);
    *pair = ops::pack_bf16x2(lo[i], hi[i]);
  });
}

template <int Threads>
cudaError_t launch_pack(const Pack& args, cudaStream_t stream) {
  static_assert(plan::ProduceLayout::kRowTokens % kPackRows == 0);
  const unsigned groups = args.rows / kPackRows;
  const unsigned y = std::min(groups, kGridYZ);
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(1 + (args.pitch - 1) / (2 * Threads), y, 1 + (groups - 1) / y);
  config.blockDim = dim3(Threads);
  config.stream = stream;
  return stamp_rows::launch_kernel<0>(config, pack_kernel<arch::kArch, Threads>, "pack_kernel",
                                      args);
}

}  // namespace fsla::produce_prefill_backward::blackwell

#define FSLA_PACK_ARM_DEFINE(Index, Threads)                                                   \
  template cudaError_t fsla::produce_prefill_backward::blackwell::launch_pack<Threads>(          \
      const fsla::produce_prefill_backward::blackwell::Pack&, cudaStream_t);
