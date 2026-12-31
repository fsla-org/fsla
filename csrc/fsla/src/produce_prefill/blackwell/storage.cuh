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
#include "common/resource/credit.cuh"
#include "common/resource/stage.cuh"
#include "common/smem_layout.cuh"
#include "plan/produce_layout.h"
#include "produce_prefill/blackwell/launch.cuh"

namespace fsla::produce_prefill::blackwell {

//: FIXED by the producer's one-tile lookahead, with one current and one incoming bias tile.
inline constexpr int kBiasStages = 2;
using BiasStages = resource::Stages<kBiasStages>;
using Accumulator = resource::Stages<1>;

//: FIXED by the roles of the family spec: eight solver warps, the issuing warp, the supply warp and two with none.
inline constexpr int kSolvers = 8, kIssuer = 8, kSupply = 9, kWarps = 12;
inline constexpr int kThreads = kWarps * ops::kBallotLanes;
//: FIXED by a token block's four lane quarters, a solver warp each.
inline constexpr int kBlockWarps = 4;
//: FIXED by the SM100 single-CTA tensor memory allocation: an accumulator a token block.
inline constexpr int kTensorColumns = Layout::kMaxBlocks * Layout::kTileColumns;
//: FIXED by the registers the CTA moves between its warpgroups (docs/specs/kernels/producer/blackwell.md#registers).
inline constexpr int kSolverRegisters = 232, kLaneRegisters = 32;

struct ControlBlock {
  resource::Credit slot[Layout::kMaxRing];
  resource::Credit bias[kBiasStages], accumulator[Layout::kMaxBlocks];
  std::uint32_t tensor_base, reserved;
};

//: The bias step's operands in 16-byte lines: a line's first elements its value, the step's second K half the zeros.
struct OperandBlock {
  uint4 ones[Layout::kBlockTokens];
  uint4 bias[kBiasStages][Layout::kTileColumns];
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

__device__ __forceinline__ void init_handoffs(ControlBlock& edges, int thread) {
  if (thread < Layout::kMaxRing) edges.slot[thread].initialize(1, 1);
  const int i = thread - Layout::kMaxRing;
  if (i >= 0 && i < kBiasStages) edges.bias[i].initialize(1, 1);
  if (i >= 0 && i < Layout::kMaxBlocks) edges.accumulator[i].initialize(1, kBlockWarps);
}

}  // namespace fsla::produce_prefill::blackwell
