// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The Blackwell intra CTA: two read blocks of a window (docs/specs/kernels/intra/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/warp.cuh"
#include "common/select.cuh"
#include "intra/blackwell/launch.cuh"
#include "plan/prefill_arms.h"

namespace fsla::intra::blackwell {

//: FIXED by the bundle: a routing tile is 64 tokens.
inline constexpr int kWriteTile = 64;
inline constexpr int kReadBlock = 2 * kWriteTile;
inline constexpr int kLaneQuarters = kReadBlock / ops::kBallotLanes;
inline constexpr int kScaleWarps = 2 * kLaneQuarters;
inline constexpr int kDrainWarps = kLaneQuarters;
inline constexpr int kIssuer = kScaleWarps + kDrainWarps;
//: FIXED by the family spec's roles: a lane for the write stages and a lane for the values' stages.
inline constexpr int kSupplyLanes = 2;
//: FIXED by the family spec's roles: four warpgroups, the last warp with no role.
inline constexpr int kWarps = 16;
inline constexpr int kThreads = kWarps * ops::kBallotLanes;

template <int kCc, int Channels, int Window, int Stamp>
__global__ __launch_bounds__(kThreads, 1) void intra_kernel(
    const __grid_constant__ Arguments args) {
  static_assert(Window % (2 * kReadBlock) == 0);
  static_assert(Channels % plan::kIntraWidths[0] == 0 && Channels >= plan::kIntraWidths[0]
                && Channels <= plan::kIntraWidths[3]);
  //: @region entry
  const int thread = static_cast<int>(threadIdx.x);
  const int warp = ops::warp_uniform(thread / ops::kBallotLanes);
  (void)args;
  (void)warp;
}

template <int Channels, int Window, int Stamp>
cudaError_t launch(const Arguments& args, std::int64_t blocks, cudaStream_t stream) {
  constexpr auto kernel = intra_kernel<arch::kArch, Channels, Window, Stamp>;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(blocks));
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args);
}

}  // namespace fsla::intra::blackwell

#define FSLA_INTRA_ARM_DEFINE(Index, Channels, Window, Stamp)                     \
  template cudaError_t fsla::intra::blackwell::launch<Channels, Window, Stamp>(   \
      const fsla::intra::blackwell::Arguments&, std::int64_t, cudaStream_t);
