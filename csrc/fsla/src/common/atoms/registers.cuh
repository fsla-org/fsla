// csrc/fsla/src/common/atoms/registers.cuh -- a warpgroup's registers, lowered or raised, one PTX instruction each.
// see docs/guides/atoms.md
#pragma once

namespace fsla {
namespace ops {

//: A WARPGROUP'S REGISTERS A THREAD, lowered or raised -- see docs/guides/atoms.md
template <int Count>
__device__ __forceinline__ void registers_down() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" : : "n"(Count));
}

template <int Count>
__device__ __forceinline__ void registers_up() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" : : "n"(Count));
}

}  // namespace ops
}  // namespace fsla
