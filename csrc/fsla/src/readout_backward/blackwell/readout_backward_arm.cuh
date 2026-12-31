// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One warp partitions consecutive tokens of a writer into independent reduction groups.
#pragma once

#include <bit>

#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"
#include "common/joint_read.cuh"
#include "common/select.cuh"
#include "common/stamp_rows.cuh"
#include "common/static_for.cuh"
#include "readout_backward/blackwell/launch.cuh"

namespace fsla::readout_backward::blackwell {

//: Four independent warps. Even the narrowest arm divides a 64-token tile exactly.
inline constexpr unsigned kThreads = 4 * ops::kBallotLanes;

template <int kCc, int Lanes>
__global__ __launch_bounds__(kThreads) void readout_backward_kernel(
    const __grid_constant__ Arguments args) {
  static_assert(Lanes >= 2 && Lanes <= ops::kBallotLanes && (Lanes & (Lanes - 1)) == 0);
  //: @region entry
  const unsigned plane = blockIdx.z * gridDim.y + blockIdx.y;
  if (plane >= args.planes) return;
  const unsigned token = blockIdx.x * (kThreads / Lanes) + threadIdx.x / Lanes;
  const unsigned group = threadIdx.x % Lanes;
  const unsigned row = plane * args.tokens + token;
  const bool owns = group < args.groups;
  const unsigned channel = owns ? group : 0;
  const auto index = std::uint64_t{row} * args.groups + channel;
  const unsigned batch = args.heads.quotient(plane);
  const unsigned head = plane - batch * args.heads.size;

  //: @region load
  const bool live = token < args.logical && owns;
  const float den = token < args.logical ? args.den[row] : 0.f;
  const auto num = live ? args.num[index] : float4{};
  const unsigned source = (batch * args.tokens + token) * args.heads.size + head;
  const auto at = std::uint64_t{source} * args.groups + channel;
  const auto dy = live ? args.dy[at] : uint2{};

  //: @region seeds
  const float r = joint_inverse(den, args.eps);
  const float4 g{ops::pair_lo(dy.x), ops::pair_hi(dy.x), ops::pair_lo(dy.y), ops::pair_hi(dy.y)};
  const uint4 dn{__float_as_uint(g.x * r), __float_as_uint(g.y * r), __float_as_uint(g.z * r),
                 __float_as_uint(g.w * r)};
  ops::store_global_u128_if(args.dn + index, dn, owns);

  //: Form the quotient before the dot. Squaring the reciprocal can underflow even for a finite result.
  const float a = __fmaf_rn(g.y, num.y * r, g.x * (num.x * r));
  const float b = __fmaf_rn(g.w, num.w * r, g.z * (num.z * r));
  float dot = a + b;
  //: Every lane participates. XOR changes only the lane bits within one token.
  static_for<std::countr_zero(static_cast<unsigned>(Lanes))>([&](auto level) {
    constexpr int kDistance = (Lanes / 2) >> decltype(level)::value;
    dot += ops::lane_xor(dot, kDistance);
  });
  ops::store_global_u32_if(args.dd + row, __float_as_uint(-dot * r), group == 0);
  if (args.reciprocal != nullptr) {
    const float value = token < args.logical ? r : 0.f;
    ops::store_global_u32_if(args.reciprocal + row, __float_as_uint(value), group == 0);
  }
}

template <int Lanes>
cudaError_t launch(const Arguments& args, cudaStream_t stream) {
  constexpr auto kernel = readout_backward_kernel<arch::kArch, Lanes>;
  //: The grid's y dimension holds at most 65,535 writers. Split larger counts across z.
  constexpr unsigned kMaxY = 65535;
  const unsigned y = args.planes < kMaxY ? args.planes : kMaxY;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(args.tokens / (kThreads / Lanes), y, 1 + (args.planes - 1) / y);
  config.blockDim = dim3(kThreads);
  config.stream = stream;
  return stamp_rows::launch_kernel<0>(config, kernel, "readout_backward_kernel", args);
}

}  // namespace fsla::readout_backward::blackwell

#define FSLA_READOUT_BACKWARD_ARM_DEFINE(Index, Lanes) \
  template cudaError_t fsla::readout_backward::blackwell::launch<Lanes>( \
      const fsla::readout_backward::blackwell::Arguments&, cudaStream_t);
