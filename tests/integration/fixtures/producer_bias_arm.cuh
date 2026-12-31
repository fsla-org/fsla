// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Isolate the component on the generated test arms, outside the public descriptor family.
#pragma once

#include "common/stamp_rows.cuh"
#include "produce_prefill_backward/blackwell/bias.cuh"

namespace fsla::produce_prefill_backward::blackwell {

template <int Cc, int Threads>
__global__ __launch_bounds__(Threads) void bias_kernel(const __grid_constant__ Bias a) {
  bias_worker<Cc, Threads>(a);
}

template <int Threads>
cudaError_t launch_bias(const Bias& args, cudaStream_t stream) {
  constexpr auto kernel = bias_kernel<arch::kArch, Threads>;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(1 + (args.total - 1) / Threads);
  config.blockDim = dim3(Threads);
  config.stream = stream;
  return stamp_rows::launch_kernel<0>(config, kernel, "bias_kernel", args);
}

}  // namespace fsla::produce_prefill_backward::blackwell

#define FSLA_BIAS_ARM_DEFINE(Index, Threads) \
  template cudaError_t fsla::produce_prefill_backward::blackwell::launch_bias<Threads>( \
      const fsla::produce_prefill_backward::blackwell::Bias&, cudaStream_t);
