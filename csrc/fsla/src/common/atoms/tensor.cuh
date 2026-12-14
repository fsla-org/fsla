// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One converged warp owns a CTA's tensor memory allocation (docs/guides/blackwell/carry.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/address.cuh"

namespace fsla::ops {

template <int Columns>
__device__ __forceinline__ void reserve_tensor(SmemAddr address) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               :
               : "r"(address), "r"(Columns)
               : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" : : : "memory");
}

template <int Columns>
__device__ __forceinline__ void release_tensor(std::uint32_t base) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
               :
               : "r"(base), "r"(Columns)
               : "memory");
}

}  // namespace fsla::ops
