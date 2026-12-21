// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The producer's shared memory, tensor memory and hand-offs (docs/guides/blackwell/producer.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/address.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"
#include "common/smem_layout.cuh"
#include "plan/produce_layout.h"
#include "produce/blackwell/launch.cuh"

namespace fsla::produce::blackwell {

using Signal = std::uint64_t;

//: A tenant's two edges: its contents ready for their reader, and released by it.
struct Exchange {
  Signal ready, released;
};

//: FIXED by the roles of the family spec: eight solver warps, the issuing warp, the supply warp and two with none.
inline constexpr int kSolvers = 8, kIssuer = 8, kSupply = 9, kWarps = 12;
inline constexpr int kThreads = kWarps * ops::kBallotLanes;
//: FIXED by a token block's four lane quarters, a solver warp each.
inline constexpr int kBlockWarps = 4;
//: FIXED by the SM100 single-CTA tensor memory allocation: an accumulator a token block.
inline constexpr int kTensorColumns = Layout::kMaxBlocks * Layout::kTileColumns;
//: FIXED by the registers the CTA moves between its warpgroups (docs/specs/kernels/producer/blackwell.md#registers).
inline constexpr int kSolverRegisters = 232, kLaneRegisters = 32;

//: FIXED by the stages the issuer may run ahead of a solver's row: a row's solve outlasts several stages.
inline constexpr int kPaces = 8, kPaceShift = 3;

struct ControlBlock {
  Exchange slot[Layout::kMaxRing];
  Exchange bias[2], accumulator[Layout::kMaxBlocks], pace[kPaces];
  std::uint32_t tensor_base, reserved;
};

//: The bias step's operands in 16-byte lines: a line's first elements its value, the step's second K half the zeros.
struct OperandBlock {
  uint4 ones[Layout::kBlockTokens];
  uint4 bias[2][Layout::kTileColumns];
  uint4 zeros[Layout::kTileColumns];
};

struct Controls;
struct Operands;
struct Stages;

struct Tensor {
  __host__ __device__ static constexpr unsigned accumulator(unsigned base, unsigned block) {
    return base + block * Layout::kTileColumns;
  }

  __host__ __device__ static constexpr unsigned quarter(unsigned base, unsigned warp) {
    return accumulator(base, warp / kBlockWarps) + ((warp % kBlockWarps * ops::kBallotLanes) << 16);
  }
};

template <class Bt>
struct Storage {
  //: FIXED by a shared operand's 16-byte line, the unit of a descriptor's fields.
  static constexpr int kLine = sizeof(uint4);
  //: FIXED by the 128-byte swizzle's period: eight lines of a stage's operand.
  static constexpr int kPeriod = 8 * Layout::kLineBytes;
  static constexpr int kBlockBytes = Layout::kBlockTokens * Layout::kLineBytes;

  using Tiles = SmemLayout<Bt, 1, One<Controls, ControlBlock>, One<Operands, OperandBlock>,
                           Rest<Stages, std::uint8_t>>;

  //: The stages tile from its first swizzle period on.
  static constexpr int kStageBytes =
      static_cast<int>(Tiles::template kCount<Stages>) - (kPeriod - kLine);
  static_assert(Tiles::kOwnBytes + Tiles::kBytes == Tiles::kBudget);
  static_assert(kStageBytes >= Layout::kMinRing
                                   * (Layout::kMaxBlocks * kBlockBytes
                                      + Layout::kTileColumns * Layout::kLineBytes));

  __host__ __device__ static constexpr unsigned line(unsigned address) {
    //: FIXED by the descriptor's 14-bit line of a CTA's shared memory.
    return (address & 0x3ffffu) / kLine;
  }

  // RUN-TIME TILE Stages: TENANTS each slot's hidden-state slices and its weight slice;
  // DECIDED BY the call's widest tile and its token blocks; NOT COMPILE TIME BECAUSE the widths, the depth and the read terms are the call's.
  __device__ static ops::SmemAddr stages() {
    auto* data = Tiles::template get<Stages>();
    const auto skip = (0u - ops::smem_addr(data)) & (kPeriod - 1);
    return ops::smem_addr(data + skip);
  }
};

//: A tenant is handed over by one arrival, an accumulator released by four solver warps and a pace by all eight.
__device__ __forceinline__ void init_handoffs(ControlBlock& edges, int thread) {
  const auto init = [](Signal& signal, int arrivals) {
    ops::mbar_init(ops::smem_addr(&signal), arrivals);
  };
  if (thread < Layout::kMaxRing) {
    init(edges.slot[thread].ready, 1);
    init(edges.slot[thread].released, 1);
  }
  const int i = thread - Layout::kMaxRing;
  if (i >= 0 && i < Layout::kMaxBlocks) {
    init(edges.bias[i].ready, 1);
    init(edges.bias[i].released, 1);
    init(edges.accumulator[i].ready, 1);
    init(edges.accumulator[i].released, kBlockWarps);
  }
  const int j = i - Layout::kMaxBlocks;
  if (j >= 0 && j < kPaces) {
    init(edges.pace[j].ready, 1);
    init(edges.pace[j].released, kSolvers);
  }
}

}  // namespace fsla::produce::blackwell
