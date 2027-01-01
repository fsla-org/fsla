// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Single-CTA tensor steps: A in tensor memory or shared memory, B in shared memory (docs/guides/blackwell/carry.md,
// docs/guides/blackwell/producer.md).
#pragma once

#include "common/atoms/tensor.cuh"

namespace fsla::ops {

//: PTX ISA tables 49 and 51. All three shared fields count 16-byte lines.
struct MatrixDescriptor {
  std::uint64_t value;

  //: FIXED by matrix-descriptor-encode. A cluster address also contains
  //: the CTA rank, which must never reach the leading dimension field.
  __host__ __device__ static constexpr unsigned local_line(SmemAddr address) {
    return (address & 0x3ffffu) >> 4;
  }

  template <int Swizzle>
  __host__ __device__ static constexpr MatrixDescriptor mn(unsigned line, unsigned leading,
                                                           unsigned stride) {
    //: FIXED by the descriptor's swizzle modes with 16-byte atomicity.
    constexpr int kWideBytes = 128;
    static_assert(Swizzle == 0 || Swizzle == kWideBytes / 4 || Swizzle == kWideBytes / 2
                  || Swizzle == kWideBytes);
    constexpr std::uint64_t kMode =
        Swizzle == 0 ? 0 : (Swizzle == kWideBytes ? 2 : (Swizzle == kWideBytes / 2 ? 4 : 6));
    return {line | (leading << 16) | (static_cast<std::uint64_t>(stride) << 32) | (1ull << 46)
            | (kMode << 61)};
  }

  //: A K-major panel with one swizzle span per row and eight rows per stride.
  template <int Swizzle>
  __host__ __device__ static constexpr MatrixDescriptor k_panel(unsigned line) {
    static_assert(Swizzle > 0);
    return mn<Swizzle>(line, 1, 8 * Swizzle / 16);
  }

  //: A K-major operand under the 128-byte swizzle, a line a row's 64 BF16 elements; a step's 16 are two 16-byte lines.
  __host__ __device__ static constexpr MatrixDescriptor k(unsigned line) {
    return k_panel<128>(line);
  }

  //: A K-major operand of 16-byte lines: a step's first eight elements a row, its last eight `leading` lines on.
  __host__ __device__ static constexpr MatrixDescriptor k_planes(unsigned line, unsigned leading) {
    //: FIXED by a core matrix's eight 16-byte lines.
    constexpr std::uint64_t kCoreLines = 8;
    return {line | (leading << 16) | (kCoreLines << 32) | (1ull << 46)};
  }
};

struct TensorInstruction {
  unsigned value;

  //: B is MN-major. A runtime output stripe has a validated whole number of eight-column groups.
  __host__ __device__ static constexpr TensorInstruction bf16_mn(unsigned columns, unsigned rows) {
    return {(1u << 4) | (1u << 7) | (1u << 10) | (1u << 16) | ((columns >> 3) << 17)
            | ((rows >> 4) << 24)};
  }

  template <int N>
  __host__ __device__ static constexpr TensorInstruction bf16(unsigned rows) {
    static_assert(N % 8 == 0);
    return bf16_mn(N, rows);
  }

  //: Both operands expose contiguous output coordinates. Bit 15 selects MN-major A.
  template <int N>
  __host__ __device__ static constexpr TensorInstruction bf16_mn(unsigned rows) {
    return {bf16<N>(rows).value | (1u << 15)};
  }

  __host__ __device__ static constexpr TensorInstruction bf16_shared(unsigned columns,
                                                                     unsigned rows) {
    return {(1u << 4) | (1u << 7) | (1u << 10) | ((columns >> 3) << 17) | ((rows >> 4) << 24)};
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

__device__ __forceinline__ unsigned transpose_octet(unsigned pair) {
  unsigned result;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(result) : "r"(pair));
  return result;
}

__device__ __forceinline__ void accumulate_sparse(TensorAddress d, TensorAddress a,
                                                  MatrixDescriptor b, TensorAddress metadata,
                                                  TensorInstruction instruction, uint4 disable,
                                                  bool issue) {
  asm volatile(
      "{ .reg .pred p, active; setp.ne.u32 p, %9, 0; setp.ne.u32 active, %10, 0; "
      "@active tcgen05.mma.sp.cta_group::1.kind::f16 [%0], [%1], %2, [%3], %4, {%5,%6,%7,%8}, p; }" ::
          "r"(d.value),
      "r"(a.value), "l"(b.value), "r"(metadata.value), "r"(instruction.value), "r"(disable.x),
      "r"(disable.y), "r"(disable.z), "r"(disable.w), "r"(1), "r"(int(issue))
      : "memory");
}

//: Both operands from shared memory, from the elected lane.
__device__ __forceinline__ void tensor_mma_shared(TensorAddress d, MatrixDescriptor a,
                                                  MatrixDescriptor b, TensorInstruction instruction,
                                                  bool add, bool issuer) {
  asm volatile(
      "{ .reg .pred p, active; setp.ne.u32 p, %4, 0; setp.ne.u32 active, %5, 0; "
      "@active tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
      :
      : "r"(d.value), "l"(a.value), "l"(b.value), "r"(instruction.value), "r"(int(add)),
        "r"(int(issuer))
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

//: A REGISTER TENSOR STEP of 16 rows by 8 columns over 16 of K, BF16 operands and FP32 sums: `a` a lane's two rows'
//: low and high K words, row by row, `b` its column's, `d` its four sums. The step takes both rows' low K before
//: their high K, which this orders -- see docs/guides/atoms.md
//: @burst
__device__ __forceinline__ void register_mma(float* d, uint4 a, uint2 b) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.x), "r"(a.z), "r"(a.y), "r"(a.w), "r"(b.x), "r"(b.y));
}

}  // namespace fsla::ops
