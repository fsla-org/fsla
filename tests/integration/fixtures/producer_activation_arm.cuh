// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Isolate the component on the generated test arms, outside the public descriptor family.
#pragma once

#include "common/stamp_rows.cuh"
#include "produce_prefill_backward/blackwell/activation.cuh"

namespace fsla::produce_prefill_backward::blackwell {

template <int Cc, int Width>
__global__ __launch_bounds__(kThreads) void activation_kernel(
    const __grid_constant__ Activation a) {
  activation_worker<Cc, Width>(a);
}

template <int Width>
cudaError_t launch_activation(const Activation& args, cudaStream_t stream) {
  constexpr auto kernel = activation_kernel<arch::kArch, Width>;
  constexpr unsigned kMaxY = 65535;
  const unsigned y = args.heads < kMaxY ? args.heads : kMaxY;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(args.count, y, args.jobs.size * (1 + (args.heads - 1) / y));
  config.blockDim = dim3(kThreads);
  config.stream = stream;
  return stamp_rows::launch_kernel<0>(config, kernel, "activation_kernel", args);
}

}  // namespace fsla::produce_prefill_backward::blackwell

#define FSLA_ACTIVATION_ARM_DEFINE(Index, Width) \
  template cudaError_t fsla::produce_prefill_backward::blackwell::launch_activation<Width>( \
      const fsla::produce_prefill_backward::blackwell::Activation&, cudaStream_t);
