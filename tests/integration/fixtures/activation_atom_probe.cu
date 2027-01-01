// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Measure one rounding boundary for a sampled CPU replay. No link to the numerical entry.
#include "common/atoms/math.cuh"

namespace {
constexpr int kThreads = 128;
__global__ void activation_root(const float* x, float* y, int n) {
  const unsigned idx = blockIdx.x * kThreads + threadIdx.x;
  if (idx < n) y[idx] = fsla::ops::sqrt_approx(x[idx]);
}
}  // namespace

extern "C" int root_samples(const float* x, float* y, int n, cudaStream_t stream) {
  activation_root<<<(n+kThreads-1)/kThreads,kThreads,0,stream>>>(x, y, n);
  return static_cast<int>(cudaGetLastError());
}
