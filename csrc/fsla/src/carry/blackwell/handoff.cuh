// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The two generations of a circular slot and the CTA's lifetime edges (docs/guides/blackwell/carry.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/barrier.cuh"
#include "common/atoms/warp.cuh"
#include "plan/carry_layout.h"

namespace fsla::carry::blackwell {

using Signal = std::uint64_t;

//: First use owns a free slot. After the first lap the phase alternates on every reuse.
template <int Size>
struct Turn {
  static_assert(Size > 0 && (Size & (Size - 1)) == 0);
  unsigned sequence;

  __host__ __device__ constexpr int index() const { return sequence & (Size - 1); }

  __host__ __device__ constexpr unsigned phase() const { return (sequence / Size) & 1; }

  __host__ __device__ constexpr bool first() const { return sequence < Size; }

  __host__ __device__ constexpr void advance() {
    ++sequence;
    if (sequence == 3 * Size) sequence = Size;
  }

  __device__ void acquire(Signal& released) const {
    if (!first()) ops::mbar_wait_suspended(ops::smem_addr(&released), phase() ^ 1);
  }

  __device__ bool available(Signal& released) const {
    return first() || ops::mbar_test(ops::smem_addr(&released), phase() ^ 1);
  }

  __device__ void wait(Signal& ready) const {
    ops::mbar_wait_suspended(ops::smem_addr(&ready), phase());
  }

  __device__ bool ready(Signal& signal) const {
    return ops::mbar_test(ops::smem_addr(&signal), phase());
  }
};

struct Exchange {
  Signal ready, released;

  __device__ void init(int producers, int consumers) {
    ops::mbar_init(ops::smem_addr(&ready), producers);
    ops::mbar_init(ops::smem_addr(&released), consumers);
  }
};

//: FIXED by the 64 tensor columns for each operand ring with eight columns per 16-element reduction step.
inline constexpr int kSteps = 8;
//: FIXED by the two independent halves of the output allocation.
inline constexpr int kBanks = 2;
//: FIXED by the four 32-lane stripes of a full TMEM slab.
inline constexpr int kGroupWarps = 4;
inline constexpr int kReader = plan::CarryLayout::kStreams - 1;

struct Handoffs {
  Exchange image;
  Exchange fold[kSteps];
  Exchange read[kBanks * kSteps];
  Exchange output[kBanks];
  std::uint32_t tensor_base;
};

struct ControlBlock {
  Handoffs edges;
  Signal reserved[(plan::CarryLayout::kControlBytes - sizeof(Handoffs)) / sizeof(Signal)];
};

static_assert(sizeof(ControlBlock) == plan::CarryLayout::kControlBytes);

using Header = Turn<plan::CarryLayout::kHeaders>;
using FoldStage = Turn<kSteps>;
using ReadStage = Turn<kSteps>;
using Bank = Turn<kBanks>;

//: Unequal K counts and empty records must never let a full bank overwrite its first stage.
struct ReadStages {
  ReadStage low, high;

  __host__ __device__ constexpr ReadStage at(Bank bank) const { return bank.index() ? high : low; }

  __host__ __device__ constexpr void save(Bank bank, ReadStage turn) {
    if (bank.index())
      high = turn;
    else
      low = turn;
  }
};

__device__ inline void init_handoffs(Handoffs& edges, plan::CarrySlot* slots, int thread) {
  constexpr int kSlots = plan::CarryLayout::kStreams * plan::CarryLayout::kHeaders;
  if (thread < kSlots) {
    auto& slot = slots[thread];
    ops::mbar_init(ops::smem_addr(&slot.header_ready), 1);
    ops::mbar_init(ops::smem_addr(&slot.routing_ready), ops::kBallotLanes);
    ops::mbar_init(ops::smem_addr(&slot.values_ready), 1);
    const int consumers = thread >= kReader * plan::CarryLayout::kHeaders ? kGroupWarps : 1;
    ops::mbar_init(ops::smem_addr(&slot.released), consumers);
  }
  const int i = thread - kSlots;
  if (i >= 0 && i < kSteps) edges.fold[i].init(kGroupWarps, 1);
  if (i >= 0 && i < kSteps * kBanks) edges.read[i].init(kGroupWarps, 1);
  if (i >= 0 && i < kBanks) edges.output[i].init(1, kGroupWarps);
  if (i == 0) edges.image.init(kGroupWarps, 1);
}

}  // namespace fsla::carry::blackwell
