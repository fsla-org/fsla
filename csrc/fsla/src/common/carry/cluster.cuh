// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The occupancy query and the launch must opt in to the same cluster and SMEM limits.
#pragma once

#include <cuda_runtime.h>

namespace fsla::carry {

struct ClusterLaunch {
  const unsigned width;
  cudaLaunchAttribute attributes[2]{};
  cudaLaunchConfig_t config{};

  ClusterLaunch(unsigned boxes, unsigned slices, unsigned cluster, unsigned threads, unsigned bytes)
      : width(cluster) {
    config.gridDim = dim3(boxes, slices);
    config.blockDim = dim3(threads);
    config.dynamicSmemBytes = bytes;
    config.attrs = attributes;
    if (cluster > 1) {
      auto& dim = attributes[config.numAttrs++];
      dim.id = cudaLaunchAttributeClusterDimension;
      dim.val.clusterDim = {cluster, 1, 1};
    }
  }

  //: FIXED by the CUDA portable cluster limit. Larger clusters require opt-in.
  static constexpr unsigned kPortable = 8;

  template <class Kernel>
  cudaError_t configure(Kernel kernel) const {
    const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             config.dynamicSmemBytes);
    if (status != cudaSuccess || width <= kPortable) return status;
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }

  template <class Kernel>
  cudaError_t capacity(Kernel kernel, int* resident) {
    *resident = 0;
    const auto status = configure(kernel);
    if (status != cudaSuccess) return status;
    if (width > kPortable) {
      int maximum = 0;
      const auto result = cudaOccupancyMaxPotentialClusterSize(&maximum, kernel, &config);
      if (result != cudaSuccess || maximum < int(width)) return result;
    }
    const auto occupancy = cudaOccupancyMaxActiveClusters(resident, kernel, &config);
    if (occupancy != cudaErrorInvalidClusterSize) return occupancy;
    //: Consume only this query's size error and propagate any other pending runtime failure.
    *resident = 0;
    const auto pending = cudaGetLastError();
    return pending == cudaErrorInvalidClusterSize ? cudaSuccess : pending;
  }
};

}  // namespace fsla::carry
