// csrc/fsla/src/common/atoms/clock.cuh -- THE CLOCK: the SM's cycle counter for the phase ledgers; a concern of the
// baseline operations (`common/ops.cuh`). see docs/guides/atoms.md
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/arch_caps.cuh"

namespace fsla {
namespace ops {

//: THE SM'S CYCLE COUNTER, for the phase ledger. -- see docs/guides/atoms.md
__device__ __forceinline__ long long cycles() {
  long long c;
  asm volatile("mov.u64 %0, %%clock64;\n" : "=l"(c));
  return c;
}

//: Both clock reads depend on the predicate, and exactly one executes for every value of the mark.
__device__ __forceinline__ long long cycles_after(long long after) {
  long long c;
  asm volatile("{ .reg .pred p;\n"
               "  setp.ne.u64 p, %1, 0;\n"
               "  @p bra nonzero;\n"
               "  mov.u64 %0, %%clock64;\n"
               "  bra done;\n"
               "nonzero: mov.u64 %0, %%clock64;\n"
               "done: }"
               : "=l"(c)
               : "l"(after));
  return c;
}

//: THE GLOBAL TIMER in nanoseconds, the clock every SM shares, for a rate read against `cycles()` -- see docs/guides/atoms.md
__device__ __forceinline__ unsigned long long global_timer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

}  // namespace ops
}  // namespace fsla
