// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The intra's roles and every barrier between them (docs/guides/blackwell/intra.md#hand-offs).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/barrier.cuh"
#include "common/atoms/registers.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"
#include "plan/intra_layout.h"

namespace fsla::intra::blackwell {

using Layout = plan::IntraLayout;

inline constexpr int kLaneQuarters = Layout::kReadBlock / ops::kBallotLanes;
inline constexpr int kScaleWarps = 2 * kLaneQuarters;
inline constexpr int kDrainWarps = kLaneQuarters;
inline constexpr int kIssuer = kScaleWarps + kDrainWarps;
//: FIXED by the family spec's roles: a lane for the write stages and a lane for the values' stages
inline constexpr int kSupplyLanes = 2;
//: FIXED by the family spec's roles: four warpgroups, the last warp with no role
inline constexpr int kWarps = 16;
inline constexpr int kThreads = kWarps * ops::kBallotLanes;

//: FIXED by the family spec's registers: the count the CTA enters at
inline constexpr int kEntryRegisters = 128;
//: FIXED by the family spec's registers: a scale thread's
inline constexpr int kScaleRegisters = 160;
//: FIXED by the family spec's registers: a drain thread's past its row's stored channels
inline constexpr int kDrainSpare = 32;

template <int Channels>
inline constexpr int kDrainRegisters = Channels + kDrainSpare;
template <int Channels>
inline constexpr int kIssueRegisters =
    kWarps / kLaneQuarters * kEntryRegisters - 2 * kScaleRegisters - kDrainRegisters<Channels>;

//: FIXED by the tensor-memory address: the lane in its upper half, the column in its lower
inline constexpr int kLaneBits = 16;

//: The tensor-memory address of `column` in the lane quarter that holds `lane`: a warp's own.
__device__ __forceinline__ ops::TensorAddress own_column(std::uint32_t base, unsigned lane,
                                                         unsigned column) {
  const unsigned quarter = lane & ~static_cast<unsigned>(ops::kBallotLanes - 1);
  return ops::TensorAddress{base + (quarter << kLaneBits)} + column;
}

//: One count a warpgroup, first in its role's branch; the entry's own count trades nothing.
template <int Count>
__device__ __forceinline__ void take_registers() {
  if constexpr (Count > kEntryRegisters)
    ops::registers_up<Count>();
  else if constexpr (Count < kEntryRegisters)
    ops::registers_down<Count>();
}

using Signal = std::uint64_t;

//: What a producer completes and what its consumer gives back.
struct Exchange {
  Signal ready, released;
};

//: Every exchange of the CTA: the write ring's stages from index zero, two a tile pair, then the values ring's.
//: `kWidened` are the write stages again, full once their rows are widened, in the arms that widen.
struct Handoffs {
  static constexpr int kValues = 2 * Layout::kMaxDepth;
  static constexpr int kScore = kValues + Layout::kMaxDepth;
  //: a set's two score tiles change hands together, a pair of levels a commit
  static constexpr int kWeights = kScore + Layout::kMostSets;
  static constexpr int kSwap = kWeights + Layout::kMostSets;
  static constexpr int kSlices = kSwap + Layout::kSwapSlots;
  static constexpr int kAccumulator = kSlices + 1;
  static constexpr int kWidened = kAccumulator + 1;
  static constexpr int kCount = kWidened + 2 * Layout::kMaxDepth;

  Exchange edge[kCount];
  std::uint32_t tensor_base;

  //: The arrivals that complete an exchange's two barriers: a commit, a copy lane or a tick is one, a role one a warp.
  //: A tile pair's values land behind its first write stage's barrier, found by a mask, beside its coefficients.
  __host__ __device__ static constexpr int ready_arrivals(int index, int pair_stages) {
    if (index < kValues) return (index & (pair_stages - 1)) == 0 ? 2 : 1;
    if (index >= kWeights && index < kSwap) return kScaleWarps;
    return index >= kSwap && index < kAccumulator ? kDrainWarps : 1;
  }

  __host__ __device__ static constexpr int released_arrivals(int index) {
    if (index >= kScore && index < kWeights) return kScaleWarps;
    return index >= kAccumulator ? kDrainWarps : 1;
  }
};

static_assert(Handoffs::kCount <= kThreads);

//: A waiter's own count of its uses of an exchange gives the phase it waits for.
struct Turn {
  unsigned uses;

  __host__ __device__ constexpr unsigned phase() const { return uses & 1u; }

  __device__ __forceinline__ void wait(Signal& ready) const {
    ops::mbar_wait_suspended(ops::smem_addr(&ready), phase());
  }

  __device__ __forceinline__ void acquire(Signal& released) const {
    ops::mbar_wait_suspended(ops::smem_addr(&released), phase() ^ 1u);
  }
};

__device__ inline void init_handoffs(Handoffs& edges, int thread, int pair_stages) {
  if (thread < Handoffs::kCount) {
    ops::mbar_init(ops::smem_addr(&edges.edge[thread].ready),
                   Handoffs::ready_arrivals(thread, pair_stages));
    ops::mbar_init(ops::smem_addr(&edges.edge[thread].released),
                   Handoffs::released_arrivals(thread));
  }
}

}  // namespace fsla::intra::blackwell
