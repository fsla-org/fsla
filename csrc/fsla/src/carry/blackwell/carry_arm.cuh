// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The resident Blackwell carry CTA (docs/specs/kernels/carry/blackwell.md).
#pragma once
#include "carry/blackwell/launch.cuh"
#include "common/carry/kernel.cuh"

namespace fsla::carry::blackwell {

template <int kCc, int Levels, int Share, int Window, int Stamp>
__global__ __launch_bounds__(kThreads, 1) void carry_kernel(
    const __grid_constant__ ScheduleInputs args) {
  static_assert(Stamp == 0);
  execute<kCc, Levels, Share, Window>(args);
}

template <int Depth, int Share, int Window, int Stamp>
cudaError_t capacity(unsigned boxes, unsigned slices, unsigned cluster, int* resident) {
  return cluster_capacity(carry_kernel<arch::kArch, Depth, Share, Window, Stamp>, boxes, slices,
                          cluster, resident);
}

template <int Depth, int Share, int Window, int Stamp>
cudaError_t launch(const ScheduleInputs& args, unsigned boxes, unsigned slices, bool dependent,
                   cudaStream_t stream) {
  return launch_team(carry_kernel<arch::kArch, Depth, Share, Window, Stamp>, "carry_kernel", args,
                     boxes, slices, dependent, stream);
}

}  // namespace fsla::carry::blackwell

#define FSLA_CARRY_ARM_DEFINE(Index, Depth, Share, Window, Stamp) \
  template cudaError_t fsla::carry::blackwell::capacity<Depth,Share,Window,Stamp>(unsigned,unsigned,unsigned,int*); \
  template cudaError_t fsla::carry::blackwell::launch<Depth, Share, Window, Stamp>( \
      const fsla::carry::blackwell::ScheduleInputs&,unsigned,unsigned,bool,cudaStream_t);
