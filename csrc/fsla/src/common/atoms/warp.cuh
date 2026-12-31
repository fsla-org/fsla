// csrc/fsla/src/common/atoms/warp.cuh -- a concern of the baseline operations (`common/ops.cuh`).
// see docs/guides/atoms.md
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/arch_caps.cuh"

namespace fsla {
namespace ops {

//: Rematerialize the warp-local lane at its use without carrying it across a long pipeline.
__device__ __forceinline__ unsigned lane_index() {
  unsigned index;
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(index));
  return index;
}

//: Elect one thread of a converged warp for a sequence of single-thread tensor instructions.
__device__ __forceinline__ bool elect_issuer() {
  unsigned leader;
  asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }"
               : "=r"(leader));
  return leader != 0;
}

//: THE n-TH SET BIT of a word (n from 0), branch free -- see docs/guides/atoms.md
__device__ __forceinline__ int nth_set_bit(uint32_t w, int n) {
  int pos = 0;
#pragma unroll
  for (int width = 16; width >= 1; width >>= 1) {
    const int c = __popc(w & ((1u << width) - 1u));
    const bool hi = n >= c;
    n -= hi ? c : 0;
    pos += hi ? width : 0;
    w = hi ? (w >> width) : w;
  }
  return pos;
}

//: A ONE-TRIP LOOP BOUND ptxas cannot see through -- see docs/guides/atoms.md
__device__ __forceinline__ int once(bool cond) {
  int n = cond ? 1 : 0;
  asm volatile("" : "+r"(n));
  return n;
}

//: A VALUE MADE OPAQUE at this use: what derives from it is formed here -- see docs/guides/atoms.md
__device__ __forceinline__ int opaque(int v) {
  int out;
  asm volatile("mov.b32 %0, %1;" : "=r"(out) : "r"(v));
  return out;
}

__device__ __forceinline__ float opaque(float v) {
  float out;
  asm volatile("mov.f32 %0, %1;" : "=f"(out) : "f"(v));
  return out;
}

//: FIXED by the ISA (a vote's word holds a warp's 32 lanes): THE LOCKSTEP UNIT'S WIDTH, deliberately not the MMA unit's -- see docs/guides/atoms.md
constexpr int kBallotLanes = 32;

//: ONE BIT PER LANE, IN LANE ORDER. -- see docs/guides/atoms.md
__device__ __forceinline__ uint32_t lane_ballot(bool pred) {
  return __ballot_sync(0xFFFFFFFFu, pred);
}

//: Union of the participating warp's mask words, one result in every lane.
__device__ __forceinline__ std::uint32_t warp_or(std::uint32_t bits) {
  return __reduce_or_sync(0xFFFFFFFFu, bits);
}

//: THE WARP'S INDEX AS A WARP-UNIFORM VALUE. -- see docs/guides/atoms.md
template <int Warps>
__device__ __forceinline__ int uniform_warp() {
  static_assert(Warps > 0 && (Warps & (Warps - 1)) == 0, "a CTA is a power of two of warps");
  constexpr int kBits = Warps == 1    ? 0
                        : Warps == 2  ? 1
                        : Warps == 4  ? 2
                        : Warps == 8  ? 3
                        : Warps == 16 ? 4
                                      : 5;
  static_assert(Warps == (1 << kBits), "a CTA is one to 32 warps, a power of two");
  int w = 0;
#pragma unroll
  for (int b = 0; b < kBits; ++b)
    w |= (__popc(__ballot_sync(0xFFFFFFFFu, ((threadIdx.x >> (5 + b)) & 1u) != 0u)) >> 5) << b;
  return w;
}

//: THE LANES BEFORE THIS ONE, as the hardware's own register rather than a value the body would have to carry
__device__ __forceinline__ uint32_t lanes_below() {
  uint32_t m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}

//: THE TWO READINGS OF A VOTE. -- see docs/guides/atoms.md
__device__ __forceinline__ int bit_count(uint32_t x) { return __popc(x); }

//: `kBallotLanes` for an empty vector: "nowhere" compares past every lane -- see docs/guides/atoms.md
__device__ __forceinline__ int first_set(uint32_t x) {
  const int f = __ffs((int)x);
  return f ? f - 1 : kBallotLanes;
}

//: THE LOWEST SET BIT'S INDEX WITH NO "NOWHERE" (-1 of an empty vector, for a use that is switched off) -- see docs/guides/atoms.md
__device__ __forceinline__ int lowest_set_raw(uint32_t x) { return __ffs((int)x) - 1; }

//: THE OTHER END OF THE SAME VOTE, for a caller consuming its lanes from the top -- see docs/guides/atoms.md
__device__ __forceinline__ int last_set(uint32_t x) { return 31 - __clz((int)x); }

//: A WORD'S HIGHEST SET BIT TAKEN: its index returned and the bit cleared; an empty word stays empty and returns -1 (a use that is switched off)
__device__ __forceinline__ int take_highest(uint32_t& x) {
  int bit;
  asm("{ .reg .u32 t; bfind.u32 %0, %1; shl.b32 t, 1, %0; not.b32 t, t; and.b32 %1, %1, t; }"
      : "=&r"(bit), "+r"(x));
  return bit;
}

//: THE LANE `delta` BELOW THIS ONE (lane 0's own value when none is), within each `width` lanes, every lane exchanging at once
template <class T>
__device__ __forceinline__ T lane_up(T x, int delta, int width = kBallotLanes) {
  return __shfl_up_sync(0xFFFFFFFFu, x, delta, width);
}

//: THE UNIT'S OWN RUNNING TOTAL. -- see docs/guides/atoms.md
template <int N>
__device__ __forceinline__ int lane_prefix_incl(int x) {
#pragma unroll
  for (int d = 1; d < N; d <<= 1) {
    asm("{ .reg .pred valid; .reg .s32 up; "
        "shfl.sync.up.b32 up|valid, %0, %1, 0, 0xffffffff; "
        "@valid add.s32 %0, %0, up; }"
        : "+r"(x)
        : "r"(d));
  }
  return x;
}

//: THE LANES' TOTAL AND THIS LANE'S PLACE IN IT BY BALLOTS, a ballot a bit of `x`, `x` under 2^`kBits`: the ballots wait on nothing of each other and take no part of the shared-memory pipe a shuffle queues in
template <int kBits>
__device__ __forceinline__ void lane_place(uint32_t lane, uint32_t x, uint32_t& before,
                                           uint32_t& all) {
  //: From the lane's number: the hardware's own mask register answers in some hundred cycles.
  const uint32_t below = (1u << lane) - 1u;
  before = 0;
  all = 0;
#pragma unroll
  for (int b = 0; b < kBits; ++b) {
    const uint32_t lanes = lane_ballot((x >> b) & 1u);
    before += static_cast<uint32_t>(bit_count(lanes & below)) << b;
    all += static_cast<uint32_t>(bit_count(lanes)) << b;
  }
}

//: THE SAME OF `K` VALUES AT ONCE, a level of the exchange across all of them before the next (docs/guides/ilp.md#a-loop-a-level)
template <int N, int K>
__device__ __forceinline__ void lane_prefix_incl_each(int (&x)[K]) {
#pragma unroll
  for (int d = 1; d < N; d <<= 1) {
    int up[K];
#pragma unroll
    for (int k = 0; k < K; ++k) up[k] = lane_up(x[k], d);
#pragma unroll
    for (int k = 0; k < K; ++k) {
      if ((int)(threadIdx.x & (kBallotLanes - 1)) >= d) x[k] += up[k];
    }
  }
}

//: one lane's value, read by all of the lanes of its `width` group (`src` an index within the group).
template <class T>
__device__ __forceinline__ T lane_broadcast(T x, int src, int width = kBallotLanes) {
  return __shfl_sync(0xFFFFFFFFu, x, src, width);
}

//: the value of the lane `mask` apart (the lane's index XOR `mask`), every lane exchanging at once.
template <class T>
__device__ __forceinline__ T lane_xor(T x, int mask) {
  return __shfl_xor_sync(0xFFFFFFFFu, x, mask);
}

//: WHETHER ANY LANE'S PREDICATE HOLDS, one answer for every lane: the vote that makes a branch on data warp-uniform
__device__ __forceinline__ bool lane_any(bool pred) { return __any_sync(0xFFFFFFFFu, pred); }

//: WHETHER EVERY LANE'S PREDICATE HOLDS, one answer for every lane
__device__ __forceinline__ bool lane_all(bool pred) { return __all_sync(0xFFFFFFFFu, pred); }

//: Nonnegative quotient capped at two rounds of the warp. All lanes supply the same operands.
struct WarpQuotient {
  int lane;

  __host__ __device__ __forceinline__ int operator()(int numerator, int denominator) const {
#ifdef __CUDA_ARCH__
    const int i = lane + 1;
    const auto low = lane_ballot(i * denominator <= numerator);
    const auto high = lane_ballot((i + kBallotLanes) * denominator <= numerator);
    return bit_count(low) + bit_count(high);
#else
    const int result = numerator / denominator;
    return result < 2 * kBallotLanes ? result : 2 * kBallotLanes;
#endif
  }
};

//: THE SUM, AND THE LARGEST, OF EVERY LANE'S VALUE, one result for every lane (one reduction instruction each, never a shuffle tree)
__device__ __forceinline__ uint32_t lane_sum(uint32_t x) {
  return __reduce_add_sync(0xFFFFFFFFu, x);
}

__device__ __forceinline__ int lane_max(int x) { return __reduce_max_sync(0xFFFFFFFFu, x); }

//: A VALUE EVERY LANE HOLDS ALIKE, MADE THE WARP'S: uniform to the compiler and held -- see docs/guides/registers.md
__device__ __forceinline__ int warp_uniform(int x) { return lane_max(x); }

__device__ __forceinline__ unsigned reverse_bits(unsigned mask) { return __brev(mask); }

}  // namespace ops
}  // namespace fsla
