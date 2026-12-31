// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/stamp_rows.cuh"
#include "produce_prefill_backward/blackwell/projection.cuh"

namespace fsla::produce_prefill_backward::blackwell {

template <int Cc, int Width>
using WeightProgram = ProjectionTile<arch::BuildTag<arch::Build{Cc}>, Width>;

template <int Cc, int Words, int Width>
__global__ __launch_bounds__((WeightProgram<Cc, Width>::kThreads), 2) void weight_kernel(const __grid_constant__ Weight a) {
  WeightProgram<Cc, Width>::template run<Words>(a);
}

template <int Words, int Width>
cudaError_t launch_weight(const Weight& args, unsigned blocks, cudaStream_t stream) {
  using Program = WeightProgram<arch::kArch, Width>;
  constexpr auto kernel = weight_kernel<arch::kArch, Words, Width>;
  constexpr auto bytes = Program::Tiles::kBytes;
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(bytes));
  if (status != cudaSuccess) return status;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(blocks);
  config.blockDim = dim3(Program::kThreads);
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  return stamp_rows::launch_kernel<0>(config, kernel, "weight_kernel", args);
}

}  // namespace fsla::produce_prefill_backward::blackwell

#define FSLA_WEIGHT_ARM_DEFINE(Index, Words, Width) \
  template cudaError_t fsla::produce_prefill_backward::blackwell::launch_weight<Words, Width>( \
      const fsla::produce_prefill_backward::blackwell::Weight&, unsigned, cudaStream_t);
