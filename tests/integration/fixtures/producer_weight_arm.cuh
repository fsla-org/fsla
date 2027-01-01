// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/stamp_rows.cuh"
#include "produce_prefill_backward/blackwell/projection.cuh"

namespace fsla::produce_prefill_backward::blackwell {

template <int Cc, int Width>
using WeightProgram = ProjectionTile<arch::BuildTag<arch::Build{Cc}>, Width>;

template <int Cc, int Words, int Width, int Packed>
__global__ __launch_bounds__((WeightProgram<Cc, Width>::kThreads), 2) void weight_kernel(const __grid_constant__ Weight a) {
  WeightProgram<Cc, Width>::template run<Words, (Packed != 0)>(a);
}

template <unsigned Threads>
__global__ __launch_bounds__(Threads) void weight_finish(float* out, const float* partials,
                                                         std::int64_t elements, unsigned count) {
  const auto at = std::int64_t{blockIdx.x} * Threads + threadIdx.x;
  if (at >= elements) return;
  float sum = out[at];
  float held[Weight::kMaxSlices - 1];
  static_for<Weight::kMaxSlices - 1>([&](auto i) {
    const bool live = i < count;
    const auto* src = partials + at + (live ? elements * i : 0);
    held[i] = __uint_as_float(
        ops::load_global_u32_if(reinterpret_cast<const std::uint32_t*>(src), live, 0));
  });
  static_for<Weight::kMaxSlices - 1>([&](auto i) {
    if (i < count) sum += held[i];
  });
  out[at] = sum;
}

template <int Words, int Width, int Packed>
cudaError_t launch_weight(const Weight& args, unsigned blocks, cudaStream_t stream) {
  using Program = WeightProgram<arch::kArch, Width>;
  constexpr auto kernel = weight_kernel<arch::kArch, Words, Width, Packed>;
  constexpr auto bytes = Program::Tiles::kBytes;
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(bytes));
  if (status != cudaSuccess) return status;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(blocks);
  config.blockDim = dim3(Program::kThreads);
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  const auto launched = stamp_rows::launch_kernel<0>(config, kernel, "weight_kernel", args);
  if (launched != cudaSuccess || args.slices == 1) return launched;

  constexpr unsigned kFinishThreads = 128;
  const auto elements = std::int64_t{args.values} * args.hidden;
  config.blockDim = dim3(kFinishThreads);
  config.gridDim = dim3(1 + (elements - 1) / kFinishThreads);
  config.dynamicSmemBytes = 0;
  return stamp_rows::launch_kernel<0>(config, weight_finish<kFinishThreads>, "weight_finish",
                                     args.value, static_cast<const float*>(args.partials),
                                     elements, args.slices - 1);
}

}  // namespace fsla::produce_prefill_backward::blackwell

#define FSLA_WEIGHT_ARM_DEFINE(Index, Words, Width, Packed) \
  template cudaError_t fsla::produce_prefill_backward::blackwell::launch_weight<Words, Width, Packed>( \
      const fsla::produce_prefill_backward::blackwell::Weight&, unsigned, cudaStream_t);
