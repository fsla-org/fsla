// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Within-window pullback with additive gradient publication.
#pragma once

#include "common/select.cuh"
#include "common/stamp_rows.cuh"
#include "intra_backward/blackwell/launch.cuh"
#include "intra_backward/blackwell/retire.cuh"
#include "intra_backward/blackwell/tile.cuh"

namespace fsla::intra_backward::blackwell {

template <int kCc, int Depth, int Widest, int Channels>
__global__ __launch_bounds__(kThreads, 1) void intra_backward_kernel(
    const __grid_constant__ Arguments args) {
  using Bt = arch::BuildTag<arch::Build{kCc}>;
  //: @region entry
  Drain<Bt, Depth> drain{};
  tile<Bt, Depth, Widest, Channels>(args, threadIdx.x, blockIdx.x, drain);
}

template <int Depth, int Widest, int Channels>
cudaError_t launch(const Arguments& args, cudaStream_t stream) {
  using Bt = arch::BuildTag<arch::Build{arch::kArch}>;
  constexpr auto kernel = intra_backward_kernel<arch::kArch, Depth, Widest, Channels>;
  const auto reserved = Storage<Bt>::reservation(args.grid.shared);
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(Storage<Bt>::Tiles::kBytes));
  if (status != cudaSuccess) return status;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(args.grid.ctas);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = reserved;
  config.stream = stream;
  return stamp_rows::launch_kernel<0>(config, kernel, "intra_backward_kernel", args);
}
}  // namespace fsla::intra_backward::blackwell

#define FSLA_INTRA_BACKWARD_ARM_DEFINE(Index, Depth, Widest, Channels) \
  template cudaError_t fsla::intra_backward::blackwell::launch<Depth,Widest,Channels>( \
    const fsla::intra_backward::blackwell::Arguments&,cudaStream_t);
