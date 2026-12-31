// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A single compiled arm for each supported depth and channel share.
#pragma once

#include "carry_backward_read/blackwell/launch.cuh"
#include "common/carry/scan_kernel.cuh"

namespace fsla::carry_backward_read::blackwell {

template <int kCc, int Levels, int Share, int Window>
__global__ __launch_bounds__(carry::pullback::kThreads, 1) void carry_backward_read_kernel(
    const __grid_constant__ Inputs args) {
  carry::pullback::scan<kCc, Levels, Share, Window, false>(args, threadIdx.x, blockIdx.x,
                                                           blockIdx.y);
}

template <int Depth, int Share, int Window>
cudaError_t capacity(unsigned boxes, unsigned slices, unsigned cluster, int* resident) {
  constexpr auto kernel = carry_backward_read_kernel<arch::kArch, Depth, Share, Window>;
  return carry::pullback::capacity<Share>(kernel, boxes, slices, cluster, resident);
}

template <int Depth, int Share, int Window>
cudaError_t launch(const Inputs& args, unsigned boxes, unsigned slices, cudaStream_t stream) {
  constexpr auto kernel = carry_backward_read_kernel<arch::kArch, Depth, Share, Window>;
  return carry::pullback::launch<Share>(kernel, "carry_backward_read_kernel", args, boxes, slices,
                                        stream);
}

}  // namespace fsla::carry_backward_read::blackwell

#define FSLA_CARRY_BACKWARD_READ_ARM_DEFINE(Index, Depth, Share, Window) \
  template cudaError_t fsla::carry_backward_read::blackwell::capacity<Depth,Share,Window>(unsigned,unsigned,unsigned,int*); \
  template cudaError_t fsla::carry_backward_read::blackwell::launch<Depth,Share,Window>( \
      const fsla::carry_backward_read::blackwell::Inputs&,unsigned,unsigned,cudaStream_t);
