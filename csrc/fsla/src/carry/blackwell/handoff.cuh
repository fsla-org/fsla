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
};

//: FIXED by the 64 tensor columns for the fold ring with eight columns per 16-element reduction step.
inline constexpr int kSteps = 8;
//: FIXED by the four 32-lane stripes of a full TMEM slab.
inline constexpr int kGroupWarps = 4;

//: FIXED by the pair of adjacent K steps issued together under one completion.
inline constexpr int kBurst = 2;
inline constexpr int kFoldStages = kSteps / kBurst;
inline constexpr int kReaders = plan::CarryLayout::kReaders;
static_assert(kFoldStages >= 2);

struct Handoffs {
  Exchange image;
  Exchange fold[kFoldStages];
  std::uint32_t tensor_base;
};

struct ControlBlock {
  Handoffs edges;
  using Layout = plan::CarryLayout;
  Signal reserved[(Layout::kControlBytes - sizeof(Handoffs)) / sizeof(Signal)];
};

static_assert(sizeof(ControlBlock) == plan::CarryLayout::kControlBytes);

using Header = Turn<plan::CarryLayout::kHeaders>;
using FoldStage = Turn<kFoldStages>;

//: Each header counts two writers. The issuer returns a stage alone, but returns
//: the image together with every reader, even in a window with no live lists.
template <class Init>
__host__ __device__ inline void for_each_handoff(Handoffs& edges, plan::CarrySlot* slots,
                                                 int thread, Init init) {
  constexpr int kSlots = plan::CarryLayout::kStreams * plan::CarryLayout::kHeaders;
  if (thread < kSlots) {
    auto& slot = slots[thread];
    init(slot.header_ready, 2);
    init(slot.values_ready, 2 * ops::kBallotLanes);
    init(slot.released, 1);
  }
  const int i = thread - kSlots;
  if (i >= 0 && i < kFoldStages) {
    init(edges.fold[i].ready, kGroupWarps);
    init(edges.fold[i].released, 1);
  }
  if (i == 0) {
    init(edges.image.ready, kGroupWarps);
    init(edges.image.released, kReaders + 1);
  }
}

__device__ inline void init_handoffs(Handoffs& edges, plan::CarrySlot* slots, int thread) {
  for_each_handoff(edges, slots, thread, [](Signal& signal, int arrivals) {
    ops::mbar_init(ops::smem_addr(&signal), arrivals);
  });
}

}  // namespace fsla::carry::blackwell
