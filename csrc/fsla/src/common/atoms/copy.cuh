// csrc/fsla/src/common/atoms/copy.cuh -- THE STAGED COPIES: global to shared without the issuing thread, their groups
// and waits, and the 16-byte quantum moved synchronously; a concern of the baseline operations (`common/ops.cuh`). see
// docs/guides/atoms.md
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/arch_caps.cuh"

#include "common/atoms/address.cuh"

namespace fsla {
namespace ops {

//: FIXED by the instruction, on every card: a copy of `cp.async` moves at most 16 bytes a thread.
//: Bytes moved by one `stage_tile`.  A FACT OF THE OPERATION, not of the -- see docs/guides/atoms.md
constexpr int kStageBytes = 16;

__device__ __forceinline__ void stage_tile(SmemAddr dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

//: THE SAME COPY WITH ITS SOURCE RUN PREDICATED: a dead quantum zero-fills and reads
//: nothing. -- see docs/guides/atoms.md
__device__ __forceinline__ void stage_tile_if(SmemAddr dst, const void* src, bool live) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
               "r"(live ? kStageBytes : 0));
}

//: THE SAME COPY OF A RUN'S FIRST `bytes` (0 to 16), the rest zero-filled. -- see docs/guides/atoms.md
__device__ __forceinline__ void stage_tile_n(SmemAddr dst, const void* src, ByteCount bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
               "r"(bytes.value));
}

//: THE SAME COPY AT A NARROWER QUANTUM. -- see docs/guides/atoms.md
template <int Bytes>
__device__ __forceinline__ void stage_run(SmemAddr dst, const void* src) {
  static_assert(Bytes == 4 || Bytes == 8 || Bytes == kStageBytes,
                "an asynchronous run is 4, 8 or `kStageBytes` bytes");
  if constexpr (Bytes == kStageBytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(dst), "l"(src), "n"(Bytes));
  }
}

//: THE SAME NARROWER COPY WITH ITS SOURCE RUN PREDICATED. -- see docs/guides/atoms.md
template <int Bytes>
__device__ __forceinline__ void stage_run_if(SmemAddr dst, const void* src, bool live) {
  static_assert(Bytes == 4 || Bytes == 8 || Bytes == kStageBytes,
                "an asynchronous run is 4, 8 or `kStageBytes` bytes");
  if constexpr (Bytes == kStageBytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
                 "r"(live ? Bytes : 0));
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n" ::"r"(dst), "l"(src), "n"(Bytes),
                 "r"(live ? Bytes : 0));
  }
}

//: Only reserved lanes write. Unused positions within a reserved unit receive zeros.
template <int Bytes>
__device__ __forceinline__ void stage_reserved(SmemAddr dst, const void* src, bool reserved,
                                               bool live) {
  static_assert(Bytes == 4 || Bytes == kStageBytes);
  if constexpr (Bytes == kStageBytes) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %3, 0; "
        "@p cp.async.cg.shared.global [%0], [%1], 16, %2; }"
        :
        : "r"(dst), "l"(src), "r"(live ? Bytes : 0), "r"(static_cast<int>(reserved))
        : "memory");
  } else {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %3, 0; "
        "@p cp.async.ca.shared.global [%0], [%1], 4, %2; }"
        :
        : "r"(dst), "l"(src), "r"(live ? Bytes : 0), "r"(static_cast<int>(reserved))
        : "memory");
  }
}

//: THE SAME COPY ISSUED BY THE LIVE LANES ALONE (the calibration rows' form). -- see
//: docs/guides/atoms.md
template <int Bytes>
__device__ __forceinline__ void stage_run_lanes(SmemAddr dst, const void* src, bool live) {
  static_assert(Bytes == 4 || Bytes == 8 || Bytes == kStageBytes,
                "an asynchronous run is 4, 8 or `kStageBytes` bytes");
  if constexpr (Bytes == kStageBytes) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n@p cp.async.cg.shared.global [%0], [%1], 16;\n}\n" ::
            "r"(dst),
        "l"(src), "r"((int)live));
  } else {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %3, 0;\n@p cp.async.ca.shared.global [%0], [%1], %2;\n}\n" ::
            "r"(dst),
        "l"(src), "n"(Bytes), "r"((int)live));
  }
}

__device__ __forceinline__ void stage_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int KeepInFlight>
__device__ __forceinline__ void stage_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(KeepInFlight));
}

//: the 16-byte quantum into shared memory, addressed.  The segment's dead rows are -- see docs/guides/atoms.md
__device__ __forceinline__ void store_shared_vec16(SmemAddr a, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}

//: the 16-byte quantum back out, addressed: four words a lane.
__device__ __forceinline__ uint4 load_shared_vec16(SmemAddr a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a)
               : "memory");
  return v;
}

//: The 16-byte quantum, synchronously. -- see docs/guides/atoms.md
__device__ __forceinline__ uint4 load_vec16(const void* p) {
  return *reinterpret_cast<const uint4*>(p);
}

//: Two consecutive lines from one 32-byte aligned address, returned in increasing word order.
__device__ __forceinline__ void load_vec32(const void* p, uint4& low, uint4& high) {
  const auto v = *reinterpret_cast<const ulonglong4_32a*>(p);
  low = make_uint4(v.x, v.x >> 32, v.y, v.y >> 32);
  high = make_uint4(v.z, v.z >> 32, v.w, v.w >> 32);
}

__device__ __forceinline__ void store_vec16(void* p, const uint4& v) {
  *reinterpret_cast<uint4*>(p) = v;
}

__device__ __forceinline__ void copy_shared_to_global_16b(void* dst, const void* src) {
  store_vec16(dst, load_vec16(src));
}

//: A RUN OF GLOBAL MEMORY PREFETCHED INTO L2 by one bulk instruction (`cp.async.bulk.prefetch.L2`, sm_90+): `bytes` a multiple of 16 from a 16-byte boundary,
//: nothing waited for -- see docs/guides/atoms.md
__device__ __forceinline__ void prefetch_l2(const void* p, ByteCount bytes, bool issuer) {
  asm volatile(
      "{ .reg .pred q; setp.ne.u32 q, %2, 0; @q cp.async.bulk.prefetch.L2.global [%0], %1; }"
      :
      : "l"(p), "r"(bytes.value), "r"(int(issuer))
      : "memory");
}

//: THE BULK COPY IN (`cp.async.bulk`, sm_90): `bytes` (a multiple of 16) of global memory from a 16-byte boundary into shared memory at `dst`, its
//: bytes completing the barrier `bar` (stated by `mbar_expect_bytes`); one thread issues it -- see docs/guides/atoms.md
__device__ __forceinline__ void stage_bulk(SmemAddr dst, const void* src, ByteCount bytes,
                                           SmemAddr bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
          "r"(dst),
      "l"(src), "r"(bytes.value), "r"(bar)
      : "memory");
}

//: A warp issues a bulk copy from its elected lane without a branch around the copy.
__device__ __forceinline__ void stage_bulk_if(SmemAddr dst, const void* src, ByteCount bytes,
                                              SmemAddr bar, bool issue) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %4, 0; "
      "@p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3]; }" ::
          "r"(dst),
      "l"(src), "r"(bytes.value), "r"(bar), "r"(static_cast<int>(issue))
      : "memory");
}

//: THE TENSOR COPY IN (`cp.async.bulk.tensor`, sm_90): the box at the coordinates of the 2-d (or 3-d) tensor `map`
//: describes, into shared memory at `dst`, its bytes completing the barrier `bar` (stated by `mbar_expect_bytes`);
//: `map` a kernel's `__grid_constant__` tensor map, one thread issues it -- see docs/guides/atoms.md
__device__ __forceinline__ void stage_box_2d(SmemAddr dst, const void* map, int c0, int c1,
                                             SmemAddr bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
      "l"(map), "r"(c0), "r"(c1), "r"(bar)
      : "memory");
}

//: Four independently addressed rows on a one-row tiled map.
__device__ __forceinline__ void stage_four_rows(SmemAddr dst, const void* map, unsigned x,
                                                uint4 rows, SmemAddr bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(dst),
      "l"(map), "r"(x), "r"(rows.x), "r"(rows.y), "r"(rows.z), "r"(rows.w), "r"(bar)
      : "memory");
}

__device__ __forceinline__ void stage_box_3d(SmemAddr dst, const void* map, int c0, int c1, int c2,
                                             SmemAddr bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(dst),
      "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(bar)
      : "memory");
}

//: The 3-d tensor copy from one lane, the warp converged around it.
__device__ __forceinline__ void stage_box_3d_if(SmemAddr dst, const void* map, int c0, int c1,
                                                int c2, SmemAddr bar, bool live) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "@p cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3, %4}], [%5];\n}\n" ::"r"(dst),
      "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "r"(static_cast<int>(live))
      : "memory");
}

//: The 4-d tensor copy from one lane, the warp converged around it.
__device__ __forceinline__ void stage_box_4d_if(SmemAddr dst, const void* map, int c0, int c1,
                                                int c2, int c3, SmemAddr bar, bool live) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %7, 0;\n"
      "@p cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3, %4, %5}], [%6];\n}\n" ::"r"(dst),
      "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar), "r"(static_cast<int>(live))
      : "memory");
}

}  // namespace ops
}  // namespace fsla
