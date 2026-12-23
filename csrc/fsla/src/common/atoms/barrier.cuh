// csrc/fsla/src/common/atoms/barrier.cuh -- a concern of the baseline operations (`common/ops.cuh`).
// see docs/guides/atoms.md
#pragma once

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/arch_caps.cuh"

#include "common/atoms/address.cuh"

namespace fsla {
namespace ops {

//: A SHARED-MEMORY BARRIER OBJECT (`mbarrier`, sm_80+) -- see docs/guides/atoms.md
__device__ __forceinline__ void mbar_init(SmemAddr a, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(a), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(SmemAddr a) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared.b64 st, [%0];\n}\n" ::"r"(a) : "memory");
}

//: THE SAME ARRIVAL PREDICATED on `live`: one `@p` instruction, never a branch around it
__device__ __forceinline__ void mbar_arrive_if(SmemAddr a, bool live) {
  asm volatile(
      "{\n.reg .b64 st;\n.reg .pred p;\nsetp.ne.b32 p, %1, 0;\n"
      "@p mbarrier.arrive.shared.b64 st, [%0];\n}\n" ::"r"(a),
      "r"(static_cast<int>(live))
      : "memory");
}

//: THE SAME SHARED PLACE IN ANOTHER CTA OF THE CLUSTER, by its rank -- see docs/guides/atoms.md
__device__ __forceinline__ SmemAddr peer_addr(SmemAddr a, uint32_t rank) {
  SmemAddr out;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(rank));
  return out;
}

//: AN ARRIVAL ON A BARRIER OF A CTA OF THE CLUSTER where `live`, releasing this thread's stores
//: to the cluster; the address is `peer_addr`'s
__device__ __forceinline__ void mbar_arrive_peer_if(SmemAddr a, bool live) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %1, 0;\n"
      "@p mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n}\n" ::"r"(a),
      "r"(static_cast<int>(live))
      : "memory");
}

//: THE BARRIERS THIS THREAD INITIALIZED MADE VISIBLE TO THE CLUSTER -- see docs/guides/atoms.md
__device__ __forceinline__ void mbar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

//: EVERY THREAD OF THE CLUSTER MEETS HERE -- see docs/guides/atoms.md
__device__ __forceinline__ void cluster_rendezvous() {
  asm volatile("barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
}

//: THIS THREAD'S STORES TO A PEER'S SHARED MEMORY MADE VISIBLE TO ITS ASYNCHRONOUS READERS
__device__ __forceinline__ void cluster_async_fence() {
  asm volatile("fence.proxy.async.shared::cluster;" ::: "memory");
}

__device__ __forceinline__ void mbar_arrive_landed(SmemAddr a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" ::"r"(a) : "memory");
}

__device__ __forceinline__ void mbar_wait(SmemAddr a, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "MBAR_WAIT_%=:\n"
      "mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n"
      "@!p bra MBAR_WAIT_%=;\n}\n" ::"r"(a),
      "r"(parity)
      : "memory");
}

//: The full warp waits for the same phase and leaves the retry loop together.
__device__ __forceinline__ void mbar_wait_suspended(SmemAddr a, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "MBAR_TRY_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
      "vote.sync.all.pred p, p, 0xffffffff;\n"
      "@!p bra.uni MBAR_TRY_%=;\n}\n" ::"r"(a),
      "r"(parity)
      : "memory");
}

//: THE SAME WAIT IN TWO: the barrier asked here, its answer waited for only at `mbar_wait_asked`, so the work between is done while it comes
__device__ __forceinline__ int mbar_ask(SmemAddr a, uint32_t parity) {
  int passed;
  asm volatile(
      "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n"
      "selp.b32 %0, 1, 0, p;\n}\n"
      : "=r"(passed)
      : "r"(a), "r"(parity)
      : "memory");
  return passed;
}

//: Nothing the barrier guards is touched before this returns.
__device__ __forceinline__ void mbar_wait_asked(int passed, SmemAddr a, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %0, 0;\nvote.sync.all.pred p, p, 0xffffffff;\n"
      "@p bra.uni MBAR_PASSED_%=;\n"
      "MBAR_AGAIN_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n"
      "vote.sync.all.pred p, p, 0xffffffff;\n"
      "@!p bra.uni MBAR_AGAIN_%=;\n"
      "MBAR_PASSED_%=:\n}\n" ::"r"(passed),
      "r"(a), "r"(parity)
      : "memory");
}

//: THE WARP SET ASIDE FOR ABOUT `nanoseconds`, twice that at most: for a wait no barrier can hold, in place of a poll that takes shared memory from every other warp
__device__ __forceinline__ void nap(uint32_t nanoseconds) {
  asm volatile("nanosleep.u32 %0;\n" ::"r"(nanoseconds) : "memory");
}

//: THE SAME WAIT FOR A BARRIER OTHER CTAS OF THE CLUSTER ARRIVE ON: it acquires what they released
__device__ __forceinline__ void mbar_wait_cluster(SmemAddr a, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "MBAR_TRY_%=:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared.b64 p, [%0], %1;\n"
      "vote.sync.all.pred p, p, 0xffffffff;\n"
      "@!p bra.uni MBAR_TRY_%=;\n}\n" ::"r"(a),
      "r"(parity)
      : "memory");
}

//: Test one live generation. A disabled test returns the chosen result without touching the barrier.
__device__ __forceinline__ bool mbar_test(SmemAddr a, uint32_t parity, bool active = true,
                                          bool skipped = false) {
  uint32_t ok;
  asm volatile(
      "{\n.reg .pred p, enabled;\n"
      "setp.ne.u32 enabled, %3, 0;\n"
      "setp.ne.u32 p, %4, 0;\n"
      "@enabled mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n"
      "selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok)
      : "r"(a), "r"(parity), "r"(int(active)), "r"(int(skipped))
      : "memory");
  return ok != 0u;
}

__device__ __forceinline__ void rendezvous() { __syncthreads(); }

//: THE WARP'S OWN EDGE, stated as the instruction -- see docs/guides/atoms.md
__device__ __forceinline__ void warp_sync() {
  asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}

//: A barrier over n threads in whole warps. Different roles arrive and wait at different instructions.
__device__ __forceinline__ void rendezvous_group(int id, int n) {
  asm volatile("barrier.cta.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

//: AN ARRIVE AT A NAMED BARRIER, without waiting -- see docs/guides/atoms.md
__device__ __forceinline__ void rendezvous_arrive(int id, int n) {
  asm volatile("barrier.cta.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

//: THE ORDER BETWEEN A UNIT'S SHARED WRITES AND THE FLAG THAT PUBLISHES THEM -- see docs/guides/atoms.md
__device__ __forceinline__ void publish_fence() { __threadfence_block(); }

//: THE ORDER BETWEEN A THREAD'S GLOBAL ACCESSES AND THE DEVICE COUNTER THAT PUBLISHES OR CONSUMES THEM: acquire and
//: release at the GPU's scope, not sequentially consistent -- see docs/guides/atoms.md
__device__ __forceinline__ void device_fence() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

//: THE ORDER BETWEEN THREADS' SHARED WRITES AND AN ASYNCHRONOUS OPERATION'S READ OF THEM -- see docs/guides/atoms.md
__device__ __forceinline__ void async_fence() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

//: Publish a cooperative grid's writes to all participating blocks.
__device__ __forceinline__ void grid_publish() { cooperative_groups::this_grid().sync(); }

//: THE DEPENDENT LAUNCH'S TWO EDGES (programmatic dependent launch, sm_90+): the primary lets its dependents launch; a dependent waits for its primaries' grids
//: to end and their writes to be visible -- see docs/guides/atoms.md
__device__ __forceinline__ void dependents_launch() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void dependency_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

//: A FLAG BETWEEN CTAS OF ONE GRID: the writer's release (its prior writes visible to whoever acquires the flag) and the reader's acquire, at GPU scope --
//: see docs/guides/atoms.md
__device__ __forceinline__ void flag_release(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t flag_acquire(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

//: AN ARRIVAL THAT STATES THE BYTES an asynchronous copy will complete the barrier's phase with (`expect_tx`), the
//: arrival a tensor copy's barrier takes -- see docs/guides/atoms.md
__device__ __forceinline__ void mbar_expect_bytes(SmemAddr a, ByteCount bytes) {
  asm volatile(
      "{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" ::"r"(a),
      "r"(bytes.value)
      : "memory");
}

__device__ __forceinline__ void mbar_expect_bytes_if(SmemAddr a, ByteCount bytes, bool live) {
  asm volatile(
      "{\n.reg .b64 st;\n.reg .pred p;\nsetp.ne.b32 p, %2, 0;\n"
      "@p mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" ::"r"(a),
      "r"(bytes.value), "r"(static_cast<int>(live))
      : "memory");
}

//: Two warps meet and agree on a further batch before publishing their counts.
__device__ __forceinline__ bool pair_pending(int id, bool more) {
  unsigned result;
  asm volatile(
      "{ .reg .pred p, q; setp.ne.b32 p, %2, 0; "
      "bar.red.or.pred q, %1, 64, p; selp.u32 %0, 1, 0, q; }"
      : "=r"(result)
      : "r"(id), "r"(static_cast<unsigned>(more))
      : "memory");
  return result != 0;
}

}  // namespace ops
}  // namespace fsla
