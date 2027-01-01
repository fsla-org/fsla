// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Cooperative geometry and range publication (docs/specs/kernels/carry_backward_plan/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "carry_backward_plan/blackwell/geometry.cuh"
#include "carry_backward_plan/blackwell/launch.cuh"
#include "carry_backward_plan/blackwell/ranges.cuh"
#include "common/arch_caps.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/warp.cuh"
#include "common/select.cuh"
#include "common/stamp_rows.cuh"

namespace fsla::carry_backward_plan::blackwell {

//: FIXED by the four planning warps in the implementation spec
inline constexpr int kThreads = 4 * ops::kBallotLanes;

//: FIXED register budget for overlapping eight transpose rows and writer selection.
inline constexpr int kRegisters = 80;
inline constexpr int kResident = arch::kCaps.regs_per_sm / (kThreads * kRegisters);

template <int kCc, int Levels, int Share, int Window>
__global__ __launch_bounds__(kThreads, kResident) void carry_backward_plan_kernel(
    const __grid_constant__ Arguments args) {
  using Bt = arch::BuildTag<arch::Build{kCc}>;
  const int thread = static_cast<int>(threadIdx.x);
  const auto block = static_cast<std::int64_t>(blockIdx.x);
  const auto blocks = static_cast<std::int64_t>(gridDim.x);
  //: @region geometry
  ops::dependents_launch();
  const int rank = ops::warp_uniform(thread / ops::kBallotLanes);
  //: Warp zero owns this CTA's probability table. All four warps
  //: participate in range generation after the one grid publication.
  if (!rank) {
    const unsigned cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    const unsigned stride = gridDim.x * gridDim.y * gridDim.z;
#pragma unroll 1
    for (unsigned writer = cta; writer < args.source.writers; writer += stride)
      select_geometry<Levels, Share, Window, Bt>(args, writer, thread);
  }
  //: @region publication
  ops::grid_publish();
  //: @region ranges
  constexpr int kWarps = kThreads / ops::kBallotLanes;
  const auto warp = block * kWarps + rank;
  write_ranges(args, blockIdx.z, gridDim.z, static_cast<int>(blockIdx.y), warp * Strip::kWords,
               blocks * kWarps * Strip::kWords, thread % ops::kBallotLanes);
}

template <int Depth, int Share, int Window>
cudaError_t launch(const Arguments& args, int sms, cudaStream_t stream) {
  constexpr auto kernel = carry_backward_plan_kernel<arch::kArch, Depth, Share, Window>;
  int resident = 0;
  const auto status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, kThreads, 0);
  if (status != cudaSuccess) return status;
  constexpr int kWords = kThreads / ops::kBallotLanes * Strip::kWords;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeCooperative;
  attribute.val.cooperative = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = carry_plan::blackwell::cooperative_grid(args.source, sms, resident, kWords);
  config.blockDim = dim3(kThreads);
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return stamp_rows::launch_kernel<0>(config, kernel, "carry_backward_plan_kernel", args);
}

}  // namespace fsla::carry_backward_plan::blackwell

#define FSLA_CARRY_BACKWARD_PLAN_ARM_DEFINE(Index, Depth, Share, Window) \
  template cudaError_t fsla::carry_backward_plan::blackwell::launch<Depth, Share, Window>( \
    const fsla::carry_backward_plan::blackwell::Arguments&, int, cudaStream_t);
