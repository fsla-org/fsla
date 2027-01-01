// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/stamp_rows.cuh"
#include "produce_prefill_backward/blackwell/projection.cuh"

namespace fsla::produce_prefill_backward::blackwell {

template <int Cc>
using HiddenProgram =
    ProjectionTile<arch::BuildTag<arch::Build{Cc}>, plan::ProduceLayout::kBlockTokens>;

template <int Cc, int Words, int Packed>
__global__ __launch_bounds__(HiddenProgram<Cc>::kThreads, 2) void hidden_kernel(
    const __grid_constant__ Hidden a) {
  HiddenProgram<Cc>::template run<Words, (Packed != 0)>(a);
}

template <int Words, int Packed>
cudaError_t launch_hidden(const Hidden& args, unsigned blocks, cudaStream_t stream) {
  using Program = HiddenProgram<arch::kArch>;
  constexpr auto kernel = hidden_kernel<arch::kArch, Words, Packed>;
  constexpr auto bytes = Program::Tiles::kBytes;
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(bytes));
  if (status != cudaSuccess) return status;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(blocks);
  config.blockDim = dim3(Program::kThreads);
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  return stamp_rows::launch_kernel<0>(config, kernel, "hidden_kernel", args);
}

}  // namespace fsla::produce_prefill_backward::blackwell

#define FSLA_HIDDEN_ARM_DEFINE(Index, Words, Packed) \
  template cudaError_t fsla::produce_prefill_backward::blackwell::launch_hidden<Words, Packed>( \
      const fsla::produce_prefill_backward::blackwell::Hidden&, unsigned, cudaStream_t);
