// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Cooperative geometry and range publication (docs/specs/kernels/carry_plan/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "carry_plan/blackwell/geometry.cuh"
#include "carry_plan/blackwell/launch.cuh"
#include "carry_plan/blackwell/ranges.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/warp.cuh"
#include "common/select.cuh"
#include "common/stamp_rows.cuh"
#include "common/torch_seam.cuh"

namespace fsla::carry_plan::blackwell {

//: FIXED by the four planning warps in the implementation spec
inline constexpr int kThreads = 4 * ops::kBallotLanes;
inline constexpr std::uint32_t kStampCap = 2 * 2 + 3;

template <int kCc, int Levels, int Share, int Window, int Stamp>
__global__ __launch_bounds__(kThreads) void carry_plan_kernel(
    const __grid_constant__ Arguments args) {
  using Bt = arch::BuildTag<arch::Build{kCc}>;
  const int thread = static_cast<int>(threadIdx.x);
  const auto block = static_cast<std::int64_t>(blockIdx.x);
  const auto blocks = static_cast<std::int64_t>(gridDim.x);
  //: @region geometry
  ops::dependents_launch();
  warpline::Cursor<kStampCap> stamps;
  if constexpr (Stamp > 0) {
    stamps = stamp_rows::warp_cursor<kStampCap>(blockIdx, gridDim, blockDim, threadIdx);
    stamps.mark(warpline::id(warpline::kLaunchBegin, 0));
    stamps.stamp(warpline::id(warpline::kPhaseBegin, 0));
  }
  const int rank = ops::warp_uniform(thread / ops::kBallotLanes);
  if (block == 0 && blockIdx.y == 0 && rank == 0) select_geometry<Levels, Share, Bt>(args, thread);
  if constexpr (Stamp > 0) stamps.stamp(warpline::id(warpline::kPhaseBegin, 1));
  //: @region publication
  ops::grid_publish();
  if constexpr (Stamp > 0) stamps.stamp(warpline::id(warpline::kPhaseBegin, 2));
  //: @region ranges
  constexpr int kWarps = kThreads / ops::kBallotLanes;
  const auto warp = block * kWarps + rank;
  write_ranges(args, static_cast<int>(blockIdx.y), warp * Strip::kWords,
               blocks * kWarps * Strip::kWords, thread % ops::kBallotLanes);
  if constexpr (Stamp > 0) {
    stamps.mark(warpline::id(warpline::kLaunchEnd, 0));
    stamps.close();
  }
}

template <int Depth, int Share, int Window, int Stamp>
void launch(const Arguments& args, int sms, cudaStream_t stream) {
  constexpr auto kernel = carry_plan_kernel<arch::kArch, Depth, Share, Window, Stamp>;
  int resident = 0;
  FSLA_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, kThreads, 0));
  STD_TORCH_CHECK(resident > 0, "carry_plan cannot fit a cooperative block");
  constexpr int kWords = kThreads / ops::kBallotLanes * Strip::kWords;
  const int planes = std::max(1, args.planes);
  const int available = sms * resident / planes;
  STD_TORCH_CHECK(available, "carry_plan cannot publish all mask planes in a cooperative grid");
  const auto work = args.planes ? (args.largest_plane_words - 1) / kWords + 1 : 1;
  const auto blocks = std::min<std::int64_t>(work, available);
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeCooperative;
  attribute.val.cooperative = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(planes));
  config.blockDim = dim3(kThreads);
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = 1;
  if constexpr (Stamp > 0) {
    if (!stamp_rows::bind(stream, "carry_plan_kernel", config.gridDim, kThreads, kStampCap)) return;
  }
  FSLA_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, args));
}

}  // namespace fsla::carry_plan::blackwell

#define FSLA_CARRY_PLAN_ARM_DEFINE(Index, Depth, Share, Window, Stamp) \
  template void fsla::carry_plan::blackwell::launch<Depth, Share, Window, Stamp>( \
    const fsla::carry_plan::blackwell::Arguments&, int, cudaStream_t);
