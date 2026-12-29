// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Cooperative geometry and range publication (docs/specs/kernels/carry_plan/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "carry_plan/blackwell/geometry.cuh"
#include "carry_plan/blackwell/launch.cuh"
#include "carry_plan/blackwell/plan_stamps.h"
#include "carry_plan/blackwell/ranges.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/warp.cuh"
#include "common/select.cuh"
#include "common/stamp_rows.cuh"

namespace fsla::carry_plan::blackwell {

//: FIXED by the four planning warps in the implementation spec
inline constexpr int kThreads = 4 * ops::kBallotLanes;

template <int kCc, int Levels, int Share, int Window, int Stamp>
__global__ __launch_bounds__(kThreads) void carry_plan_kernel(
    const __grid_constant__ Arguments args) {
  using Bt = arch::BuildTag<arch::Build{kCc}>;
  const int thread = static_cast<int>(threadIdx.x);
  const auto block = static_cast<std::int64_t>(blockIdx.x);
  const auto blocks = static_cast<std::int64_t>(gridDim.x);
  //: @region geometry
  ops::dependents_launch();
  warpline::Cursor<PlanStamps::kCapacity> stamps;
  if constexpr (Stamp > 0) {
    stamps = stamp_rows::warp_cursor<PlanStamps::kCapacity>(blockIdx, gridDim, blockDim, threadIdx);
    stamps.mark(warpline::id(warpline::kLaunchBegin, 0));
    stamps.stamp(warpline::id(warpline::kPhaseBegin, PlanStamps::kGeometry));
  }
  const int rank = ops::warp_uniform(thread / ops::kBallotLanes);
  //: Warp zero owns this CTA's probability table. All four warps
  //: participate in range generation after the one grid publication.
  if (!rank) {
    const unsigned cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    const unsigned stride = gridDim.x * gridDim.y * gridDim.z;
#pragma unroll 1
    for (unsigned writer = cta; writer < args.writers; writer += stride)
      select_geometry<Levels, Share, Window, Bt>(args, writer, thread);
  }
  if constexpr (Stamp > 0)
    stamps.stamp(warpline::id(warpline::kPhaseBegin, PlanStamps::kPublication));
  //: @region publication
  ops::grid_publish();
  if constexpr (Stamp > 0) stamps.stamp(warpline::id(warpline::kPhaseBegin, PlanStamps::kRanges));
  //: @region ranges
  constexpr int kWarps = kThreads / ops::kBallotLanes;
  const auto warp = block * kWarps + rank;
  write_ranges(args, blockIdx.z, gridDim.z, static_cast<int>(blockIdx.y), warp * Strip::kWords,
               blocks * kWarps * Strip::kWords, thread % ops::kBallotLanes);
  if constexpr (Stamp > 0) {
    stamps.mark(warpline::id(warpline::kLaunchEnd, 0));
    stamps.close();
  }
}

template <int Depth, int Share, int Window, int Stamp>
cudaError_t launch(const Arguments& args, int sms, cudaStream_t stream) {
  constexpr auto kernel = carry_plan_kernel<arch::kArch, Depth, Share, Window, Stamp>;
  int resident = 0;
  const auto status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, kThreads, 0);
  if (status != cudaSuccess) return status;
  constexpr int kWords = kThreads / ops::kBallotLanes * Strip::kWords;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeCooperative;
  attribute.val.cooperative = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = cooperative_grid(args, sms, resident, kWords);
  config.blockDim = dim3(kThreads);
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return stamp_rows::launch_kernel<Stamp, PlanStamps::kCapacity>(config, kernel,
                                                                 "carry_plan_kernel", args);
}

}  // namespace fsla::carry_plan::blackwell

#define FSLA_CARRY_PLAN_ARM_DEFINE(Index, Depth, Share, Window, Stamp) \
  template cudaError_t fsla::carry_plan::blackwell::launch<Depth, Share, Window, Stamp>( \
    const fsla::carry_plan::blackwell::Arguments&, int, cudaStream_t);
