// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One activation translation unit per physical routing width.
#pragma once

#include "common/stamp_rows.cuh"
#include "produce_prefill_backward/blackwell/activation.cuh"

namespace fsla::produce_prefill_backward::blackwell {

template <int kCc, int Width>
__global__ __launch_bounds__(kThreads) void produce_prefill_backward_kernel(
    const __grid_constant__ Activation a) {
  activation_worker<kCc, Width>(a);
}

template <int Width>
cudaError_t launch_activation(const Activation& args, cudaStream_t stream) {
  constexpr auto kernel = produce_prefill_backward_kernel<arch::kArch, Width>;
  const unsigned y = args.heads < kGridYZ ? args.heads : kGridYZ;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(args.count, y, args.jobs.size * (1 + (args.heads - 1) / y));
  config.blockDim = dim3(kThreads);
  config.stream = stream;
  return stamp_rows::launch_kernel<0>(config, kernel, "produce_prefill_backward_kernel", args);
}

}  // namespace fsla::produce_prefill_backward::blackwell

#define FSLA_ACTIVATION_ARM_DEFINE(Index, Width) \
  template cudaError_t fsla::produce_prefill_backward::blackwell::launch_activation<Width>( \
      const fsla::produce_prefill_backward::blackwell::Activation&, cudaStream_t);
