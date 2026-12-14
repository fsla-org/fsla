// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Single-CTA tensor-memory A and shared-memory B (docs/guides/blackwell/carry.md).
#pragma once

#include "common/atoms/tensor.cuh"

namespace fsla::ops {

//: PTX ISA tables 49 and 51. All three shared fields count 16-byte lines.
struct MatrixDescriptor {
  std::uint64_t value;

  template <int Swizzle>
  __host__ __device__ static constexpr MatrixDescriptor mn(unsigned line, unsigned leading,
                                                           unsigned stride) {
    //: FIXED by the two swizzle modes with 16-byte atomicity used here.
    constexpr int kWideBytes = 128;
    static_assert(Swizzle == 0 || Swizzle == kWideBytes / 2 || Swizzle == kWideBytes);
    constexpr std::uint64_t kMode = Swizzle == 0 ? 0 : (Swizzle == kWideBytes / 2 ? 4 : 2);
    return {line | (leading << 16) | (static_cast<std::uint64_t>(stride) << 32) | (1ull << 46)
            | (kMode << 61)};
  }
};

struct TensorInstruction {
  unsigned value;

  template <int N>
  __host__ __device__ static constexpr TensorInstruction bf16(unsigned rows) {
    static_assert(N % 8 == 0);
    return {(1u << 4) | (1u << 7) | (1u << 10) | (1u << 16) | ((N >> 3) << 17)
            | ((rows >> 4) << 24)};
  }
};

__device__ __forceinline__ void tensor_mma(TensorAddress d, TensorAddress a, MatrixDescriptor b,
                                           TensorInstruction instruction, uint4 disable, bool add) {
  asm volatile(
      "{ .reg .pred p; setp.ne.u32 p, %8, 0; "
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, {%4,%5,%6,%7}, p; }"
      :
      : "r"(d.value), "r"(a.value), "l"(b.value), "r"(instruction.value), "r"(disable.x),
        "r"(disable.y), "r"(disable.z), "r"(disable.w), "r"(int(add))
      : "memory");
}

__device__ __forceinline__ void commit_tensor(SmemAddr completion) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :
               : "r"(completion)
               : "memory");
}

}  // namespace fsla::ops
