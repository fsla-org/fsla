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

//: A warp supplies two 128-bit fragments over sixteen tensor lanes.
__device__ __forceinline__ void write_tensor_half(TensorAddress address, uint4 data) {
  asm volatile("tcgen05.st.sync.aligned.16x128b.x2.b32 [%0], {%1,%2,%3,%4};" ::"r"(address.value),
               "r"(data.x), "r"(data.y), "r"(data.z), "r"(data.w)
               : "memory");
}

//: Eight adjacent FP32 columns in a warp’s own 32 lanes.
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

//: A warp reads sixteen adjacent FP32 columns in its own 32 lanes: a lane holds its own row's run.
struct TensorRun {
  float values[16];
};

__device__ __forceinline__ TensorRun read_tensor_run(TensorAddress address) {
  TensorRun x;
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
      : "=f"(x.values[0]), "=f"(x.values[1]), "=f"(x.values[2]), "=f"(x.values[3]),
        "=f"(x.values[4]), "=f"(x.values[5]), "=f"(x.values[6]), "=f"(x.values[7]),
        "=f"(x.values[8]), "=f"(x.values[9]), "=f"(x.values[10]), "=f"(x.values[11]),
        "=f"(x.values[12]), "=f"(x.values[13]), "=f"(x.values[14]), "=f"(x.values[15])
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

//: A warp's 32 lanes each read or write adjacent 32-bit columns of their own row: 8, 16 or 32 of them.
struct TensorWords8 {
  std::uint32_t values[8];
};

struct TensorWords16 {
  std::uint32_t values[16];
};

struct TensorWords32 {
  std::uint32_t values[32];
};

__device__ __forceinline__ void write_tensor_words(TensorAddress address, const TensorWords8& x) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
               :
               : "r"(address.value), "r"(x.values[0]), "r"(x.values[1]), "r"(x.values[2]),
                 "r"(x.values[3]), "r"(x.values[4]), "r"(x.values[5]), "r"(x.values[6]),
                 "r"(x.values[7])
               : "memory");
}

__device__ __forceinline__ void write_tensor_words(TensorAddress address, const TensorWords16& x) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
      "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
      :
      : "r"(address.value), "r"(x.values[0]), "r"(x.values[1]), "r"(x.values[2]), "r"(x.values[3]),
        "r"(x.values[4]), "r"(x.values[5]), "r"(x.values[6]), "r"(x.values[7]), "r"(x.values[8]),
        "r"(x.values[9]), "r"(x.values[10]), "r"(x.values[11]), "r"(x.values[12]),
        "r"(x.values[13]), "r"(x.values[14]), "r"(x.values[15])
      : "memory");
}

__device__ __forceinline__ TensorWords32 read_tensor_words(TensorAddress address) {
  TensorWords32 result;
  auto& x = result.values;
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
      : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]), "=r"(x[4]), "=r"(x[5]), "=r"(x[6]),
        "=r"(x[7]), "=r"(x[8]), "=r"(x[9]), "=r"(x[10]), "=r"(x[11]), "=r"(x[12]), "=r"(x[13]),
        "=r"(x[14]), "=r"(x[15]), "=r"(x[16]), "=r"(x[17]), "=r"(x[18]), "=r"(x[19]), "=r"(x[20]),
        "=r"(x[21]), "=r"(x[22]), "=r"(x[23]), "=r"(x[24]), "=r"(x[25]), "=r"(x[26]), "=r"(x[27]),
        "=r"(x[28]), "=r"(x[29]), "=r"(x[30]), "=r"(x[31])
      : "r"(address.value)
      : "memory");
  return result;
}

//: A 16-row stripe with eight words per row, two words in each of two rows per lane.
__device__ __forceinline__ void write_tensor_stripe(TensorAddress address, uint4 data) {
  asm volatile("tcgen05.st.sync.aligned.16x256b.x1.b32 [%0], {%1,%2,%3,%4};"
               :
               : "r"(address.value), "r"(data.x), "r"(data.y), "r"(data.z), "r"(data.w)
               : "memory");
}

//: The warp owns 16 rows. Each octet contributes four values per lane.
template <int Octets>
struct TensorStripe {
  float data[Octets * 4];
};

template <int Octets>
__device__ __forceinline__ TensorStripe<Octets> read_tensor_stripe(TensorAddress address) {
  static_assert(Octets == 1 || Octets == 4 || Octets == 8);
  TensorStripe<Octets> result;
  auto& x = result.data;
  if constexpr (Octets == 1) {
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x1.b32 "
        "{%0,%1,%2,%3}, [%4];"
        : "=f"(x[0]), "=f"(x[1]), "=f"(x[2]), "=f"(x[3])
        : "r"(address.value)
        : "memory");
  } else if constexpr (Octets == 4) {
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x4.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=f"(x[0]), "=f"(x[1]), "=f"(x[2]), "=f"(x[3]), "=f"(x[4]), "=f"(x[5]), "=f"(x[6]),
          "=f"(x[7]), "=f"(x[8]), "=f"(x[9]), "=f"(x[10]), "=f"(x[11]), "=f"(x[12]), "=f"(x[13]),
          "=f"(x[14]), "=f"(x[15])
        : "r"(address.value)
        : "memory");
  } else if constexpr (Octets == 8) {
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x8.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
        : "=f"(x[0]), "=f"(x[1]), "=f"(x[2]), "=f"(x[3]), "=f"(x[4]), "=f"(x[5]), "=f"(x[6]),
          "=f"(x[7]), "=f"(x[8]), "=f"(x[9]), "=f"(x[10]), "=f"(x[11]), "=f"(x[12]), "=f"(x[13]),
          "=f"(x[14]), "=f"(x[15]), "=f"(x[16]), "=f"(x[17]), "=f"(x[18]), "=f"(x[19]), "=f"(x[20]),
          "=f"(x[21]), "=f"(x[22]), "=f"(x[23]), "=f"(x[24]), "=f"(x[25]), "=f"(x[26]), "=f"(x[27]),
          "=f"(x[28]), "=f"(x[29]), "=f"(x[30]), "=f"(x[31])
        : "r"(address.value)
        : "memory");
  }
  return result;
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
