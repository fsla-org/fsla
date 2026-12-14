// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Cooperative geometry and range publication (docs/specs/kernels/carry_plan/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "carry_plan/blackwell/launch.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/warp.cuh"
#include "common/select.cuh"
#include "common/stamp_rows.cuh"
#include "common/torch_seam.cuh"

namespace fsla::carry_plan::blackwell {

//: FIXED by the four planning warps in the implementation spec
inline constexpr int kThreads = 4 * ops::kBallotLanes;
inline constexpr std::uint32_t kStampCap = 2 * 2 + 3;

//: Geometry stub. One aligned line on the inner axis and a box filled in storage order.
template <int Depth, int Share, int Capacity>
__device__ __forceinline__ void select_geometry(const Arguments& args, int lane) {
  auto& out = *args.record;
  constexpr plan::CarryLayout layout{Depth, Share};
  constexpr int kLevels = Depth;
  constexpr int kSlots = (plan::kCarryMaxGroup + 1) * kLevels;
  if (lane < Depth) {
    const int level = args.order[lane];
    int room = layout.leaves();
#pragma unroll
    for (int i = 0; i < kLevels; ++i) {
      if (i < lane) room = max(1, room >> ops::last_set(args.widths[args.order[i]]));
    }
    out.box[level] = min(room, args.widths[level]);
    out.fold.order[lane] = out.read.order[lane] = level;
    out.fold.extent[level] = out.read.extent[level] = lane == 0 ? layout.kUnit : 1;
  }
  if (lane == 0) {
    out.fold.lines = out.read.lines = Depth;
    constexpr auto rings = layout.partition(Capacity, Depth, Depth, 2);
    out.rings = rings;
  }
#pragma unroll
  for (int i = 0; i < kSlots; i += ops::kBallotLanes) {
    const int slot = i + lane;
    const int row = slot / Depth;
    const int level = slot % Depth;
    if (row <= args.group) out.range_base[row][level] = args.masks[row][level].digit_base;
  }
}

//: Range stub. A present word permits every in-bounds token. No bit can suppress a contribution.
__device__ __forceinline__ void write_ranges(const Arguments& args, std::int64_t first,
                                             std::int64_t stride) {
  const auto count = args.record->read.lines ? args.mask_words : 0;
#pragma unroll 1
  for (auto word = first; word < count; word += stride) args.ranges[word] = ~std::uint32_t{0};
}

template <int kCc, int Levels, int Share, int Window, int Stamp>
__global__ __launch_bounds__(kThreads) void carry_plan_kernel(
    const __grid_constant__ Arguments args) {
  using Bt = arch::BuildTag<arch::Build{kCc}>;
  constexpr int capacity = Bt::kTraits.caps.smem_per_cta_optin;
  const int thread = static_cast<int>(threadIdx.x);
  const auto block = static_cast<std::int64_t>(blockIdx.x);
  const auto blocks = static_cast<std::int64_t>(gridDim.x);
  ops::dependents_launch();
  warpline::Cursor<kStampCap> stamps;
  if constexpr (Stamp > 0) {
    stamps = stamp_rows::warp_cursor<kStampCap>(blockIdx, gridDim, blockDim, threadIdx);
    stamps.mark(warpline::id(warpline::kLaunchBegin, 0));
    stamps.stamp(warpline::id(warpline::kPhaseBegin, 0));
  }
  if (block == 0 && thread < ops::kBallotLanes)
    select_geometry<Levels, Share, capacity>(args, thread);
  if constexpr (Stamp > 0) stamps.stamp(warpline::id(warpline::kPhaseBegin, 1));
  ops::grid_publish();
  if constexpr (Stamp > 0) stamps.stamp(warpline::id(warpline::kPhaseBegin, 2));
  write_ranges(args, block * kThreads + thread, blocks * kThreads);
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
  const auto work = args.mask_words ? (args.mask_words - 1) / kThreads + 1 : 1;
  const auto blocks = std::min<std::int64_t>(work, sms * resident);
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeCooperative;
  attribute.val.cooperative = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(blocks));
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
