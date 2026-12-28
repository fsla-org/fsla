// csrc/fsla/src/common/atoms/memory.cuh -- THE LOADS AND STORES: shared and global accesses addressed rather than
// indexed, plain and predicated in the instruction; a concern of the baseline operations (`common/ops.cuh`). see
// docs/guides/atoms.md
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/arch_caps.cuh"

#include "common/atoms/address.cuh"
#include "common/atoms/math.cuh"

namespace fsla {
namespace ops {

__device__ __forceinline__ void store_bf16x2(__nv_bfloat16* p, uint32_t v) {
  *reinterpret_cast<uint32_t*>(p) = v;
}

//: a byte off shared memory, zero-extended (the fold ring's row).
__device__ __forceinline__ uint32_t load_shared_u8(SmemAddr a) {
  uint32_t v;
  asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}

//: FOUR 8 BY 8 MATRICES OF 16-BIT VALUES into shared memory from an accumulator's layout (`stmatrix` x4): register `i` a thread's two values of
//: matrix `i` (row lane / 4, columns 2 (lane % 4) and on), lane `l` the address of matrix `l / 8`'s row `l % 8`, 16 bytes -- see
//: docs/guides/atoms.md
__device__ __forceinline__ void store_matrix_x4(SmemAddr a, uint32_t r0, uint32_t r1, uint32_t r2,
                                                uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(r0),
               "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}

//: TWO 8 BY 8 MATRICES OF 16-BIT VALUES LOADED in their own layout (`ldmatrix` x2), one collective load of the whole warp: lanes 0-7 and
//: 8-15 give the matrices' 16-byte rows, and lane `l` receives, a matrix a word, row `l / 4`'s elements `2 (l % 4)` and the next -- see
//: docs/guides/atoms.md
__device__ __forceinline__ uint2 load_matrix_x2(SmemAddr row) {
  uint2 v;
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "r"(row)
               : "memory");
  return v;
}

//: Transpose sixteen rows of sixteen bytes. Lane t receives rows t/4 and t/4+8 of the result.
__device__ __forceinline__ uint2 load_byte_matrix_transposed(SmemAddr row) {
  uint2 v;
  asm volatile("ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "r"(row)
               : "memory");
  return v;
}

//: TWO 8 BY 8 MATRICES the same way (`stmatrix` x2): lanes 0-15 the addresses of their rows -- see docs/guides/atoms.md
__device__ __forceinline__ void store_matrix_x2(SmemAddr a, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.shared.b16 [%0], {%1, %2};" ::"r"(a), "r"(r0), "r"(r1)
               : "memory");
}

//: a byte into shared memory, addressed (the fold's index maps).
__device__ __forceinline__ void store_shared_u8(SmemAddr a, uint8_t v) {
  asm volatile("st.shared.u8 [%0], %1;" ::"r"(a), "h"((uint16_t)v) : "memory");
}

//: A SEQUENTIAL SHARED STORE, ADDRESSED RATHER THAN INDEXED. -- see docs/guides/atoms.md
__device__ __forceinline__ void store_shared_u16(SmemAddr a, uint16_t v) {
  asm volatile("st.shared.u16 [%0], %1;" ::"r"(a), "h"(v) : "memory");
}

//: A SHARED WORD ACCESS, ADDRESSED RATHER THAN INDEXED for the same reason -- see docs/guides/atoms.md
__device__ __forceinline__ void store_shared_u32(SmemAddr a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}

__device__ __forceinline__ void store_shared_f32(SmemAddr a, float v) {
  asm volatile("st.shared.f32 [%0], %1;" ::"r"(a), "f"(v) : "memory");
}

//: THE SAME STORE PREDICATED on `live`: one `@p STS`, never a branch around it. -- see docs/guides/atoms.md
__device__ __forceinline__ void store_shared_f32_if(SmemAddr a, float v, bool live) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p st.shared.f32 [%0], %1;\n}\n" ::"r"(a),
               "f"(v), "r"(static_cast<int>(live))
               : "memory");
}

//: A WORD, A PAIR AND AN fp32 LOADED where `live`, 0 elsewhere: one `@p LDS`, never a branch around it, so a lane
//: whose store is predicated off reads no word another lane writes. -- see docs/guides/atoms.md
__device__ __forceinline__ uint32_t load_shared_u32_if(SmemAddr a, bool live) {
  uint32_t v = 0u;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p ld.shared.u32 %0, [%1];\n}\n"
               : "+r"(v)
               : "r"(a), "r"(static_cast<int>(live))
               : "memory");
  return v;
}

//: A WORD FROM GLOBAL MEMORY INTO A REGISTER: asked where this is written and waited where the word is first used, so a load issued a step ahead
//: of its use costs its issue and nothing else -- see docs/guides/atoms.md
__device__ __forceinline__ uint32_t load_global_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

//: TWO OR FOUR ADJACENT WORDS FROM GLOBAL MEMORY IN ONE LOAD, its address aligned to them: asked where this is written and waited where they are first used
template <int Words>
__device__ __forceinline__ void load_global_words(const void* p, uint32_t (&v)[Words]) {
  static_assert(Words == 2 || Words == 4, "a load brings two or four words");
  if constexpr (Words == 2)
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(v[0]), "=r"(v[1]) : "l"(p) : "memory");
  else
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                 : "l"(p)
                 : "memory");
}

//: THE SAME from global memory: where `live` is false no address is read, and the word is `otherwise`
__device__ __forceinline__ uint32_t load_global_u32_if(const uint32_t* p, bool live,
                                                       uint32_t otherwise) {
  uint32_t v = otherwise;
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p ld.global.u32 %0, [%1];\n}\n"
               : "+r"(v)
               : "l"(p), "r"(static_cast<int>(live))
               : "memory");
  return v;
}

__device__ __forceinline__ uint4 load_global_vector_if(const void* ptr, bool live) {
  uint4 out{};
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %5, 0; @p ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4]; }"
               : "+r"(out.x), "+r"(out.y), "+r"(out.z), "+r"(out.w)
               : "l"(ptr), "r"(int(live))
               : "memory");
  return out;
}

__device__ __forceinline__ unsigned load_shared_byte_if(SmemAddr address, bool live) {
  unsigned v = 0;
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %2, 0; @p ld.shared.u8 %0, [%1]; }"
               : "+r"(v)
               : "r"(address), "r"(int(live))
               : "memory");
  return v;
}

__device__ __forceinline__ uint2 load_shared_u64_if(SmemAddr a, bool live) {
  uint2 v = make_uint2(0u, 0u);
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %3, 0;\n@p ld.shared.v2.u32 {%0, %1}, [%2];\n}\n"
               : "+r"(v.x), "+r"(v.y)
               : "r"(a), "r"(static_cast<int>(live))
               : "memory");
  return v;
}

__device__ __forceinline__ float load_shared_f32_if(SmemAddr a, bool live) {
  return __uint_as_float(load_shared_u32_if(a, live));
}

//: TWO fp32 AT ONCE, an 8-byte aligned pair. -- see docs/guides/atoms.md
__device__ __forceinline__ void store_shared_f32x2(SmemAddr a, float x, float y) {
  asm volatile("st.shared.v2.f32 [%0], {%1,%2};" ::"r"(a), "f"(x), "f"(y) : "memory");
}

//: THE WORD AND THE PAIR PREDICATED on `live`, as `store_shared_f32_if`. -- see docs/guides/atoms.md
__device__ __forceinline__ void store_shared_u16_if(SmemAddr a, uint32_t v, bool live) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p st.shared.u16 [%0], %1;\n}\n" ::"r"(a),
               "h"(static_cast<uint16_t>(v)), "r"(static_cast<int>(live))
               : "memory");
}

//: A packed channel pair and a padded mass octet, respectively. Completion
//: credits the byte count on the same destination CTA as the data.
__device__ __forceinline__ void send_peer_word(SmemAddr dst, unsigned word, SmemAddr ready) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
               :
               : "r"(dst), "r"(word), "r"(ready)
               : "memory");
}

__device__ __forceinline__ void send_peer_vector(SmemAddr dst, uint4 v, SmemAddr ready) {
  asm volatile(
      "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
      "[%0], {%1,%2,%3,%4}, [%5];"
      :
      : "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(ready)
      : "memory");
}

//: 16 BYTES STORED TO A CTA OF THE CLUSTER where `live`; the address is `peer_addr`'s
__device__ __forceinline__ void store_peer_v4_if(SmemAddr a, uint4 v, bool live) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %5, 0;\n"
      "@p st.shared::cluster.v4.b32 [%0], {%1, %2, %3, %4};\n}\n" ::"r"(a),
      "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(static_cast<int>(live))
      : "memory");
}

__device__ __forceinline__ void store_shared_u32_if(SmemAddr a, uint32_t v, bool live) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p st.shared.u32 [%0], %1;\n}\n" ::"r"(a),
               "r"(v), "r"(static_cast<int>(live))
               : "memory");
}

//: Publish an aligned four-word record from each participating lane.
__device__ __forceinline__ void store_shared_u128_if(SmemAddr a, uint4 v, bool live) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %5, 0;\n"
      "@p st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n}\n" ::"r"(a),
      "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(static_cast<int>(live))
      : "memory");
}

__device__ __forceinline__ void store_shared_u64_if(SmemAddr a, uint32_t lo, uint32_t hi,
                                                    bool live) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %3, 0;\n@p st.shared.v2.u32 [%0], {%1, %2};\n}\n" ::"r"(a),
      "r"(lo), "r"(hi), "r"(static_cast<int>(live))
      : "memory");
}

__device__ __forceinline__ void store_shared_f32x2_if(SmemAddr a, float x, float y, bool live) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %3, 0;\n@p st.shared.v2.f32 [%0], {%1,%2};\n}\n" ::"r"(a),
      "f"(x), "f"(y), "r"(static_cast<int>(live))
      : "memory");
}

//: A BYTE STORED where `live`, as `store_shared_u32_if` -- see docs/guides/atoms.md
__device__ __forceinline__ void store_shared_u8_if(SmemAddr a, uint32_t v, bool live) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p st.shared.u8 [%0], %1;\n}\n" ::"r"(a),
               "r"(v), "r"(static_cast<int>(live))
               : "memory");
}

//: GLOBAL STORES PREDICATED on `live`: one `@p STG` of 1, 2, 4, 8 or 16 bytes, never a branch around it -- see
//: docs/guides/atoms.md
__device__ __forceinline__ void store_global_u8_if(void* p, uint32_t v, bool live) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p st.global.u8 [%0], %1;\n}\n" ::"l"(
                   __cvta_generic_to_global(p)),
               "r"(v), "r"(static_cast<int>(live))
               : "memory");
}

__device__ __forceinline__ void store_global_u16_if(void* p, uint32_t v, bool live) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p st.global.u16 [%0], %1;\n}\n" ::"l"(
                   __cvta_generic_to_global(p)),
               "h"(static_cast<unsigned short>(v)), "r"(static_cast<int>(live))
               : "memory");
}

__device__ __forceinline__ void store_global_u32_if(void* p, uint32_t v, bool live) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p st.global.u32 [%0], %1;\n}\n" ::"l"(
                   __cvta_generic_to_global(p)),
               "r"(v), "r"(static_cast<int>(live))
               : "memory");
}

__device__ __forceinline__ void store_global_u64_if(void* p, uint2 v, bool live) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %3, 0;\n@p st.global.v2.u32 [%0], {%1, %2};\n}\n" ::"l"(
          __cvta_generic_to_global(p)),
      "r"(v.x), "r"(v.y), "r"(static_cast<int>(live))
      : "memory");
}

__device__ __forceinline__ void store_global_u128_if(void* p, uint4 v, bool live) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %5, 0;\n@p st.global.v4.u32 [%0], {%1, %2, %3, %4};\n}\n" ::
          "l"(__cvta_generic_to_global(p)),
      "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(static_cast<int>(live))
      : "memory");
}

//: Two consecutive 16-byte lines at a 32-byte aligned address.
__device__ __forceinline__ void store_global_u256_if(void* p, uint4 lo, uint4 hi, bool live) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "@p st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n}\n" ::"l"(
          __cvta_generic_to_global(p)),
      "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w), "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w),
      "r"(static_cast<int>(live))
      : "memory");
}

//: ONE 8-BYTE WORD PAIR from shared memory. -- see docs/guides/atoms.md
__device__ __forceinline__ uint2 load_shared_u64(SmemAddr a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}

__device__ __forceinline__ uint4 load_shared_u128(SmemAddr a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a));
  return v;
}

//: Read a live record before returning its shared slot. Inactive lanes get zero.
__device__ __forceinline__ uint4 snapshot_shared_if(SmemAddr a, bool live) {
  uint4 v{};
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %5, 0; "
      "@p ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4]; }"
      : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w)
      : "r"(a), "r"(int(live))
      : "memory");
  return v;
}

//: ONE 16-BYTE QUANTUM from shared memory. -- see docs/guides/atoms.md
__device__ __forceinline__ uint4 load_shared_v4(SmemAddr a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a)
               : "memory");
  return v;
}

//: TWO 8x8 MATRICES OF 16-BIT ELEMENTS, TRANSPOSED, one collective load of the whole warp: a lane's `row` is a matrix row's 16 bytes' address
//: (lanes 0-7 the first matrix's rows, 8-15 the second's), and lane `l` receives, a matrix a word, column `l / 4`'s element of row
//: `2 (l % 4)` in the low half and of row `2 (l % 4) + 1` in the high. -- see docs/guides/atoms.md
__device__ __forceinline__ uint2 load_matrix_x2_transposed(SmemAddr row) {
  uint2 v;
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "r"(row)
               : "memory");
  return v;
}

//: one amplitude out of a staged factor row, by ADDRESS.  Its index is a digit, so -- see docs/guides/atoms.md
__device__ __forceinline__ void store_shared_u64(SmemAddr a, uint32_t lo, uint32_t hi) {
  asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(lo), "r"(hi) : "memory");
}

__device__ __forceinline__ float load_shared_f32(SmemAddr a) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory");
  return v;
}

__device__ __forceinline__ unsigned short load_shared_u16(SmemAddr a) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t load_shared_u32(SmemAddr a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}

//: One element, rounded to nearest-even exactly as `pack_bf16x2` rounds each of -- see docs/guides/atoms.md
__device__ __forceinline__ void store_bf16(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

//: One fp32 element, stored where it will later be read as a summand rather than -- see docs/guides/atoms.md
__device__ __forceinline__ void store_f32(float* p, float v) { *p = v; }

}  // namespace ops
}  // namespace fsla
