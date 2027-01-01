// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Bias reduction and its split passes.
#pragma once

#include "common/stamp_rows.cuh"
#include "produce_prefill_backward/blackwell/bias.cuh"

namespace fsla::produce_prefill_backward::blackwell {

enum class BiasPass { kSum, kPartial, kFinish };

template <int Cc, int Threads, BiasPass Pass>
__global__ __launch_bounds__(Threads) void bias_kernel(const __grid_constant__ Bias a) {
  if constexpr (Pass == BiasPass::kSum) bias_worker<Cc, Threads>(a);
  if constexpr (Pass == BiasPass::kPartial) bias_slice<Threads>(a);
  if constexpr (Pass == BiasPass::kFinish) bias_finish<Threads>(a);
}

template <int Threads>
cudaError_t launch_bias(const Bias& args, cudaStream_t stream) {
  constexpr auto kernel = bias_kernel<arch::kArch, Threads, BiasPass::kSum>;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(1 + (args.total - 1) / Threads);
  config.blockDim = dim3(Threads);
  config.stream = stream;
  if (!args.split || args.tiles < Bias::kSlices)
    return stamp_rows::launch_kernel<0>(config, kernel, "bias_kernel", args);
  config.gridDim.y = Bias::kSlices;
  const auto launched = stamp_rows::launch_kernel<0>(
      config, bias_kernel<arch::kArch, Threads, BiasPass::kPartial>, "bias_slice_kernel", args);
  if (launched != cudaSuccess) return launched;
  config.gridDim.y = 1;
  return stamp_rows::launch_kernel<0>(config, bias_kernel<arch::kArch, Threads, BiasPass::kFinish>,
                                      "bias_finish_kernel", args);
}

}  // namespace fsla::produce_prefill_backward::blackwell

#define FSLA_BIAS_ARM_DEFINE(Index, Threads) \
  template cudaError_t fsla::produce_prefill_backward::blackwell::launch_bias<Threads>( \
      const fsla::produce_prefill_backward::blackwell::Bias&, cudaStream_t);
