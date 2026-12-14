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

struct TensorAddress {
  std::uint32_t value;

  __host__ __device__ constexpr TensorAddress operator+(unsigned columns) const {
    return {value + columns};
  }
};

//: A warp reads or writes eight adjacent FP32 columns in its own 32 lanes.
struct TensorOctet {
  float values[8];
};

__device__ __forceinline__ TensorOctet read_tensor_octet(TensorAddress address) {
  TensorOctet x;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=f"(x.values[0]), "=f"(x.values[1]), "=f"(x.values[2]), "=f"(x.values[3]),
                 "=f"(x.values[4]), "=f"(x.values[5]), "=f"(x.values[6]), "=f"(x.values[7])
               : "r"(address.value)
               : "memory");
  return x;
}

__device__ __forceinline__ void write_tensor_octet(TensorAddress address, const TensorOctet& x) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
               :
               : "r"(address.value), "f"(x.values[0]), "f"(x.values[1]), "f"(x.values[2]),
                 "f"(x.values[3]), "f"(x.values[4]), "f"(x.values[5]), "f"(x.values[6]),
                 "f"(x.values[7])
               : "memory");
}

//: A 16-row stripe with eight words per row, two words in each of two rows per lane.
__device__ __forceinline__ void write_tensor_stripe(TensorAddress address, uint4 data) {
  asm volatile("tcgen05.st.sync.aligned.16x256b.x1.b32 [%0], {%1,%2,%3,%4};"
               :
               : "r"(address.value), "r"(data.x), "r"(data.y), "r"(data.z), "r"(data.w)
               : "memory");
}

__device__ __forceinline__ void tensor_reads_done() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" : : : "memory");
}

__device__ __forceinline__ void tensor_writes_done() {
  asm volatile("tcgen05.wait::st.sync.aligned;" : : : "memory");
}

__device__ __forceinline__ void before_tensor_handoff() {
  asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
}

__device__ __forceinline__ void after_tensor_handoff() {
  asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
}

}  // namespace fsla::ops
