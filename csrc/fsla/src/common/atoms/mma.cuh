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

  //: The same with B K-major: a row's digits lie side by side.
  template <int N>
  __host__ __device__ static constexpr TensorInstruction bf16_rows(unsigned rows) {
    static_assert(N % 8 == 0);
    return {(1u << 4) | (1u << 7) | (1u << 10) | ((N >> 3) << 17) | ((rows >> 4) << 24)};
  }

  //: Unsigned bytes with signed 32-bit sums, B K-major.
  template <int N>
  __host__ __device__ static constexpr TensorInstruction u8(unsigned rows) {
    static_assert(N % 8 == 0);
    return {(2u << 4) | ((N >> 3) << 17) | ((rows >> 4) << 24)};
  }
};

//: Only the elected lane issues a step, and only if the list reaches its first K position.
template <unsigned Offset>
__device__ __forceinline__ void tensor_mma(TensorAddress d, TensorAddress a, MatrixDescriptor b,
                                           TensorInstruction instruction, uint4 disable, bool add,
                                           bool issuer, unsigned count) {
  asm volatile(
      "{ .reg .pred p, selected, active; setp.ne.u32 p, %8, 0; setp.ne.u32 selected, %9, 0; "
      "setp.gt.and.u32 active, %10, %11, selected; "
      "@active tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, {%4,%5,%6,%7}, p; }"
      :
      : "r"(d.value), "r"(a.value), "l"(b.value), "r"(instruction.value), "r"(disable.x),
        "r"(disable.y), "r"(disable.z), "r"(disable.w), "r"(int(add)), "r"(int(issuer)), "r"(count),
        "n"(Offset)
      : "memory");
}

//: The integer step, K 32: only the elected lane issues it, and only where `active`.
__device__ __forceinline__ void tensor_gram(TensorAddress d, TensorAddress a, MatrixDescriptor b,
                                            TensorInstruction instruction, bool add, bool issuer,
                                            bool active) {
  asm volatile(
      "{ .reg .pred p, selected, live; setp.ne.u32 p, %4, 0; setp.ne.u32 selected, %5, 0; "
      "setp.ne.and.u32 live, %6, 0, selected; "
      "@live tcgen05.mma.cta_group::1.kind::i8 [%0], [%1], %2, %3, p; }"
      :
      : "r"(d.value), "r"(a.value), "l"(b.value), "r"(instruction.value), "r"(int(add)),
        "r"(int(issuer)), "r"(int(active))
      : "memory");
}

//: The same accumulating step where `active`, a flag formed once for a run of steps.
__device__ __forceinline__ void tensor_mma_if(TensorAddress d, TensorAddress a, MatrixDescriptor b,
                                              TensorInstruction instruction, uint4 disable,
                                              int active) {
  asm volatile(
      "{ .reg .pred p, active; setp.eq.u32 p, 0, 0; setp.ne.u32 active, %8, 0; "
      "@active tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, {%4,%5,%6,%7}, p; }"
      :
      : "r"(d.value), "r"(a.value), "l"(b.value), "r"(instruction.value), "r"(disable.x),
        "r"(disable.y), "r"(disable.z), "r"(disable.w), "r"(active)
      : "memory");
}

__device__ __forceinline__ void commit_tensor(SmemAddr completion, bool issuer) {
  asm volatile(
      "{ .reg .pred active; setp.ne.u32 active, %1, 0; "
      "@active tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0]; }"
      :
      : "r"(completion), "r"(int(issuer))
      : "memory");
}

}  // namespace fsla::ops
