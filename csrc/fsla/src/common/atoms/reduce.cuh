// csrc/fsla/src/common/atoms/reduce.cuh -- a concern of `common/ops.cuh`. see docs/guides/atoms.md
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/arch_caps.cuh"

#include "common/atoms/address.cuh"

namespace fsla {
namespace ops {

//: A SHARED COUNTER'S TAKE -- see docs/guides/atoms.md
__device__ __forceinline__ uint32_t atom_shared_add_u32(SmemAddr a, uint32_t v) {
  uint32_t old;
  asm volatile("atom.shared.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(a), "r"(v) : "memory");
  return old;
}

//: AN fp32 GLOBAL REDUCTION, fire-and-forget, its address global -- see docs/guides/atoms.md
__device__ __forceinline__ void red_global_add_f32(float* p, float v) {
  asm volatile("red.global.add.noftz.f32 [%0], %1;\n" ::"l"(__cvta_generic_to_global(p)), "f"(v)
               : "memory");
}

//: THE SAME REDUCTION PREDICATED on `live`: one `@p RED`, never a branch around it -- see docs/guides/atoms.md
__device__ __forceinline__ void red_global_add_f32_if(float* p, float v, bool live) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p red.global.add.noftz.f32 [%0], %1;\n}\n" ::"l"(
          __cvta_generic_to_global(p)),
      "f"(v), "r"(static_cast<int>(live))
      : "memory");
}

//: TWO ADJACENT fp32 GLOBAL REDUCTIONS IN ONE -- see docs/guides/atoms.md
__device__ __forceinline__ void red_global_add_v2_f32(float* p, float x, float y) {
  asm volatile("red.global.add.noftz.v2.f32 [%0], {%1, %2};\n" ::"l"(__cvta_generic_to_global(p)),
               "f"(x), "f"(y)
               : "memory");
}

//: THE SAME PAIR PREDICATED on `live`: one `@p RED`, never a branch around it -- see docs/guides/atoms.md
__device__ __forceinline__ void red_global_add_v2_f32_if(float* p, float x, float y, bool live) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %3, 0;\n@p red.global.add.v2.f32 [%0], {%1, %2};\n}\n" ::
          "l"(__cvta_generic_to_global(p)),
      "f"(x), "f"(y), "r"(static_cast<int>(live))
      : "memory");
}

//: FOUR ADJACENT fp32 GLOBAL REDUCTIONS IN ONE, unguarded: a lane with nothing to add adds zeros to a live row
__device__ __forceinline__ void red_global_add_v4_f32(float* p, float x, float y, float z,
                                                      float w) {
  asm volatile(
      "red.global.add.noftz.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(__cvta_generic_to_global(p)),
      "f"(x), "f"(y), "f"(z), "f"(w)
      : "memory");
}

//: A prefix of up to eight vectors, eight channels apart.
template <unsigned Groups>
__device__ __forceinline__ void red_global_add_segment(float* row, const float (&v)[4 * Groups],
                                                       unsigned vectors) {
  static_assert(Groups == 4 || Groups == 8);
  if constexpr (Groups == 4) {
    asm volatile(
        "{\n"
        "segment_%=: .branchtargets done_%=, s1_%=, s2_%=, s3_%=, s4_%=;\n"
        "brx.idx %1, segment_%=;\n"
        "s4_%=: red.global.add.noftz.v4.f32 [%0+96], {%14,%15,%16,%17};\n"
        "s3_%=: red.global.add.noftz.v4.f32 [%0+64], {%10,%11,%12,%13};\n"
        "s2_%=: red.global.add.noftz.v4.f32 [%0+32], {%6,%7,%8,%9};\n"
        "s1_%=: red.global.add.noftz.v4.f32 [%0+0], {%2,%3,%4,%5};\n"
        "done_%=: }"
        :
        : "l"(__cvta_generic_to_global(row)), "r"(vectors), "f"(v[0]), "f"(v[1]), "f"(v[2]),
          "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]), "f"(v[8]), "f"(v[9]), "f"(v[10]),
          "f"(v[11]), "f"(v[12]), "f"(v[13]), "f"(v[14]), "f"(v[15])
        : "memory");
  } else {
    asm volatile(
        "{\n"
        "segment_%=: .branchtargets done_%=, s1_%=, s2_%=, s3_%=, s4_%=, s5_%=, s6_%=, s7_%=, s8_%=;\n"
        "brx.idx %1, segment_%=;\n"
        "s8_%=: red.global.add.noftz.v4.f32 [%0+224], {%30,%31,%32,%33};\n"
        "s7_%=: red.global.add.noftz.v4.f32 [%0+192], {%26,%27,%28,%29};\n"
        "s6_%=: red.global.add.noftz.v4.f32 [%0+160], {%22,%23,%24,%25};\n"
        "s5_%=: red.global.add.noftz.v4.f32 [%0+128], {%18,%19,%20,%21};\n"
        "s4_%=: red.global.add.noftz.v4.f32 [%0+96], {%14,%15,%16,%17};\n"
        "s3_%=: red.global.add.noftz.v4.f32 [%0+64], {%10,%11,%12,%13};\n"
        "s2_%=: red.global.add.noftz.v4.f32 [%0+32], {%6,%7,%8,%9};\n"
        "s1_%=: red.global.add.noftz.v4.f32 [%0+0], {%2,%3,%4,%5};\n"
        "done_%=: }"
        :
        : "l"(__cvta_generic_to_global(row)), "r"(vectors), "f"(v[0]), "f"(v[1]), "f"(v[2]),
          "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]), "f"(v[8]), "f"(v[9]), "f"(v[10]),
          "f"(v[11]), "f"(v[12]), "f"(v[13]), "f"(v[14]), "f"(v[15]), "f"(v[16]), "f"(v[17]),
          "f"(v[18]), "f"(v[19]), "f"(v[20]), "f"(v[21]), "f"(v[22]), "f"(v[23]), "f"(v[24]),
          "f"(v[25]), "f"(v[26]), "f"(v[27]), "f"(v[28]), "f"(v[29]), "f"(v[30]), "f"(v[31])
        : "memory");
  }
}

//: Four-bit membership. A full group issues one aligned vector. The other
//: cases share suffixes and never touch an inactive scalar.
__device__ __forceinline__ void red_global_add_masked4(float* p, unsigned bits, float x, float y,
                                                       float z, float w) {
  asm volatile(
      "{\n"
      "mask_%=: .branchtargets end_%=, m1_%=, m2_%=, m3_%=, m4_%=, m5_%=, m6_%=, m7_%=, m8_%=, m9_%=, m10_%=, m11_%=, m12_%=, m13_%=, m14_%=, m15_%=;\n"
      "brx.idx %1, mask_%=;\n"
      "m1_%=: red.global.add.noftz.f32 [%0+0], %2;\n"
      "bra end_%=;\n"
      "m2_%=: red.global.add.noftz.f32 [%0+4], %3;\n"
      "bra end_%=;\n"
      "m3_%=: red.global.add.noftz.f32 [%0+4], %3;\n"
      "bra m1_%=;\n"
      "m4_%=: red.global.add.noftz.f32 [%0+8], %4;\n"
      "bra end_%=;\n"
      "m5_%=: red.global.add.noftz.f32 [%0+8], %4;\n"
      "bra m1_%=;\n"
      "m6_%=: red.global.add.noftz.f32 [%0+8], %4;\n"
      "bra m2_%=;\n"
      "m7_%=: red.global.add.noftz.f32 [%0+8], %4;\n"
      "bra m3_%=;\n"
      "m8_%=: red.global.add.noftz.f32 [%0+12], %5;\n"
      "bra end_%=;\n"
      "m9_%=: red.global.add.noftz.f32 [%0+12], %5;\n"
      "bra m1_%=;\n"
      "m10_%=: red.global.add.noftz.f32 [%0+12], %5;\n"
      "bra m2_%=;\n"
      "m11_%=: red.global.add.noftz.f32 [%0+12], %5;\n"
      "bra m3_%=;\n"
      "m12_%=: red.global.add.noftz.f32 [%0+12], %5;\n"
      "bra m4_%=;\n"
      "m13_%=: red.global.add.noftz.f32 [%0+12], %5;\n"
      "bra m5_%=;\n"
      "m14_%=: red.global.add.noftz.f32 [%0+12], %5;\n"
      "bra m6_%=;\n"
      "m15_%=: red.global.add.noftz.v4.f32 [%0], {%2,%3,%4,%5};\n"
      "end_%=: }"
      :
      : "l"(__cvta_generic_to_global(p)), "r"(bits), "f"(x), "f"(y), "f"(z), "f"(w)
      : "memory");
}

//: At most two rows per lane. Each row has the same prefix of one to
//: four vectors, spaced eight channels apart. An empty lane skips both.
__host__ __device__ constexpr unsigned row_prefix_index(unsigned vectors, bool low, bool high) {
  return (low ? vectors : 0u) + (high && vectors ? 4u : 0u);
}

template <unsigned First>
__device__ __forceinline__ void red_global_add_rows(float* const (&row)[2], const uint4 (&v)[2][4],
                                                    unsigned vectors, bool low, bool high) {
  const unsigned index = row_prefix_index(vectors, low, high);
  asm volatile(
      "{\n"
      "rows_%=: .branchtargets end_%=, a1_%=, a2_%=, a3_%=, a4_%=, b1_%=, b2_%=, b3_%=, b4_%=;\n"
      "brx.idx %2, rows_%=;\n"
      "b1_%=: red.global.add.noftz.v4.f32 [%1+%35], {%19,%20,%21,%22};\n"
      "bra a1_%=;\n"
      "b2_%=: red.global.add.noftz.v4.f32 [%1+%36], {%23,%24,%25,%26};\n"
      "red.global.add.noftz.v4.f32 [%1+%35], {%19,%20,%21,%22};\n"
      "bra a2_%=;\n"
      "b3_%=: red.global.add.noftz.v4.f32 [%1+%37], {%27,%28,%29,%30};\n"
      "red.global.add.noftz.v4.f32 [%1+%36], {%23,%24,%25,%26};\n"
      "red.global.add.noftz.v4.f32 [%1+%35], {%19,%20,%21,%22};\n"
      "bra a3_%=;\n"
      "b4_%=: red.global.add.noftz.v4.f32 [%1+%38], {%31,%32,%33,%34};\n"
      "red.global.add.noftz.v4.f32 [%1+%37], {%27,%28,%29,%30};\n"
      "red.global.add.noftz.v4.f32 [%1+%36], {%23,%24,%25,%26};\n"
      "red.global.add.noftz.v4.f32 [%1+%35], {%19,%20,%21,%22};\n"
      "a4_%=: red.global.add.noftz.v4.f32 [%0+%38], {%15,%16,%17,%18};\n"
      "a3_%=: red.global.add.noftz.v4.f32 [%0+%37], {%11,%12,%13,%14};\n"
      "a2_%=: red.global.add.noftz.v4.f32 [%0+%36], {%7,%8,%9,%10};\n"
      "a1_%=: red.global.add.noftz.v4.f32 [%0+%35], {%3,%4,%5,%6};\n"
      "end_%=:\n"
      "}" ::"l"(__cvta_generic_to_global(row[0])),
      "l"(__cvta_generic_to_global(row[1])), "r"(index), "r"(v[0][0].x), "r"(v[0][0].y),
      "r"(v[0][0].z), "r"(v[0][0].w), "r"(v[0][1].x), "r"(v[0][1].y), "r"(v[0][1].z),
      "r"(v[0][1].w), "r"(v[0][2].x), "r"(v[0][2].y), "r"(v[0][2].z), "r"(v[0][2].w),
      "r"(v[0][3].x), "r"(v[0][3].y), "r"(v[0][3].z), "r"(v[0][3].w), "r"(v[1][0].x),
      "r"(v[1][0].y), "r"(v[1][0].z), "r"(v[1][0].w), "r"(v[1][1].x), "r"(v[1][1].y),
      "r"(v[1][1].z), "r"(v[1][1].w), "r"(v[1][2].x), "r"(v[1][2].y), "r"(v[1][2].z),
      "r"(v[1][2].w), "r"(v[1][3].x), "r"(v[1][3].y), "r"(v[1][3].z), "r"(v[1][3].w),
      "n"(4 * First), "n"(4 * First + 32), "n"(4 * First + 64), "n"(4 * First + 96)
      : "memory");
}

//: A COUNTER'S TAKE BY A WARP'S LEAD, every lane adding -- see docs/guides/atoms.md
__device__ __forceinline__ int atom_global_add_lead(int* p, int v, bool lead) {
  int old;
  asm volatile("atom.global.add.u32 %0, [%1], %2;\n"
               : "=r"(old)
               : "l"(__cvta_generic_to_global(p)), "r"(lead ? v : 0)
               : "memory");
  return old;
}

//: A COUNTER'S INCREMENT WHERE `live`, predicated, wrapping past `limit`, its old value into `old`'s register (kept
//: where not `live`): not aggregated, so the value is waited on only where it is read -- see
//: docs/guides/atoms.md
__device__ __forceinline__ int atom_global_inc_if(int* p, int limit, bool live, int old) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %3, 0;\n@p atom.global.inc.u32 %0, [%1], %2;\n}\n"
               : "+r"(old)
               : "l"(__cvta_generic_to_global(p)), "r"(limit), "r"(static_cast<int>(live))
               : "memory");
  return old;
}

//: A JOIN'S COUNT WHERE `live`, predicated: one add releasing and acquiring at the device's scope -- see
//: docs/guides/atoms.md
__device__ __forceinline__ int atom_global_add_acq_rel_if(int* p, int v, bool live, int old) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %3, 0;\n"
      "@p atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n}\n"
      : "+r"(old)
      : "l"(__cvta_generic_to_global(p)), "r"(v), "r"(static_cast<int>(live))
      : "memory");
  return old;
}

//: an fp32 shared-memory add, the CTA's own.
__device__ __forceinline__ void red_shared_add_f32(SmemAddr a, float v) {
  asm volatile("red.shared.add.f32 [%0], %1;\n" ::"r"(a), "f"(v) : "memory");
}

//: ONE CONTRIBUTION INTO A SHARED BITSET, FIRE AND FORGET -- see docs/guides/atoms.md
__device__ __forceinline__ void or_shared_u32(SmemAddr a, uint32_t v) {
  asm volatile("red.shared.or.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}

//: THE SAME OVER THE COUNTING MONOID. -- see docs/guides/atoms.md
__device__ __forceinline__ void red_shared_add_u32(SmemAddr a, uint32_t v) {
  asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}

//: ONE CONTRIBUTION INTO A SHARED ACCUMULATOR, FIRE AND FORGET. -- see docs/guides/atoms.md
__device__ __forceinline__ void fan_in_add(float* p, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(x) : "memory");
}

__device__ __forceinline__ void fan_in_count_if(std::uint64_t* p, std::uint64_t x, bool live) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p red.global.add.u64 [%0], %1;\n}\n" ::"l"(
          __cvta_generic_to_global(p)),
      "l"(x), "r"(static_cast<int>(live))
      : "memory");
}

}  // namespace ops
}  // namespace fsla
