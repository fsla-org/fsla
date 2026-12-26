// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The resident Blackwell carry CTA (docs/specs/kernels/carry/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include "carry/api.cuh"
#include "common/select.cuh"
#include "plan/carry_layout.h"

namespace fsla::carry::blackwell {

inline constexpr int kThreads = plan::CarryPair::kWarps * 32;

//: Occupancy query only. There is no launch binding until the numerical carry is built.
template <int kCc, int Levels, int Share, int Window, int Stamp>
__global__ __launch_bounds__(kThreads, 1) void carry_kernel() {}

template <int Depth, int Share, int Window, int Stamp>
int resident_clusters(int cluster) {
  using Bt = arch::BuildTag<arch::Build{arch::kArch}>;
  constexpr int bytes = Bt::kTraits.caps.smem_per_cta_optin;
  constexpr auto kernel = carry_kernel<arch::kArch, Depth, Share, Window, Stamp>;
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)
      != cudaSuccess)
    return 0;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim.x = static_cast<unsigned>(cluster);
  attribute.val.clusterDim.y = 1;
  attribute.val.clusterDim.z = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(cluster));
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = bytes;
  config.attrs = &attribute;
  config.numAttrs = 1;
  int count = 0;
  return cudaOccupancyMaxActiveClusters(&count, kernel, &config) == cudaSuccess ? count : 0;
}

}  // namespace fsla::carry::blackwell

#define FSLA_CARRY_ARM_DEFINE(Index, Depth, Share, Window, Stamp)                     \
  template int fsla::carry::blackwell::resident_clusters<Depth, Share, Window, Stamp>(int);
