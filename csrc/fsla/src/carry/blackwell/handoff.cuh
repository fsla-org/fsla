// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The two generations of a circular slot and the CTA's lifetime edges (docs/guides/blackwell/carry.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/barrier.cuh"
#include "common/atoms/memory.cuh"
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

//: FIXED by the 128 tensor columns of the coefficient ring both phases share, eight columns per 16-element step.
inline constexpr int kSteps = 16;
//: FIXED by the four 32-lane stripes of a full TMEM slab.
inline constexpr int kGroupWarps = 4;

//: FIXED by the pair of adjacent K steps issued together under one completion.
inline constexpr int kBurst = 2;
inline constexpr int kFoldStages = kSteps / kBurst;
inline constexpr int kWorkers = plan::CarryLayout::kWorkers;
inline constexpr int kPartials = plan::CarryLayout::kPartials;
inline constexpr int kReadGroups = plan::CarryLayout::kReadGroups;
inline constexpr int kSlabs = plan::CarryLayout::kMaxSlabs;
static_assert(kFoldStages >= 2);

//: A stage holds fold or read coefficients, whichever phase fills it: the ring is the two phases' in turn.
//: The image is ready once every worker of the cluster has stored the rows it owes it, and
//: released once every CTA of the cluster has ended its read phase; `done` is this CTA's own.
//: A slab is captured once its rows are in registers: its fold may then overwrite it.
//: A partial block is ready after its group's last read step and released once drained.
struct Handoffs {
  Exchange image;
  Exchange ring[2][kFoldStages];
  Exchange partial[kPartials];
  Signal captured[kSlabs];
  Signal done;
  std::uint32_t tensor_base;
};

//: A party's view of the stage ring. The index is the count of bursts issued, the same for both
//: lane halves: a 128-row fold step reads both halves' coefficients at one column address. Each
//: (half, stage) has a ready and a release of its own, and a party keeps the parity of its own
//: uses of each, a bit a stage a half, so a wait never tests a phase it did not see begin.
struct Ring {
  unsigned sequence, odd;

  __host__ __device__ constexpr void advance() { ++sequence; }

  __host__ __device__ constexpr unsigned index() const { return sequence & (kFoldStages - 1); }

  __host__ __device__ static constexpr unsigned bit(unsigned half, unsigned index) {
    return 1u << (index + kFoldStages * half);
  }

  //: The parity of the ready this use completes; its release's is the same, one use on.
  __host__ __device__ constexpr unsigned phase(unsigned half, unsigned index) const {
    return (odd >> (index + kFoldStages * half)) & 1u;
  }

  __host__ __device__ constexpr void used(unsigned half, unsigned index) {
    odd ^= bit(half, index);
  }

  //: A stage is written only once the issuer has released this half's use before it. A first
  //: use waits on the phase before the barrier's first, which is complete from the start.
  __device__ void acquire(Exchange (&ring)[2][kFoldStages], unsigned half, unsigned index) const {
    ops::mbar_wait_suspended(ops::smem_addr(&ring[half][index].released), phase(half, index) ^ 1u);
  }
};

//: FIXED at two slots a stage of the coefficient ring: a slot holds a burst from its first copy, a
//: stage only from its expansion.
inline constexpr int kBurstSlots = 2 * kFoldStages;
//: FIXED by the scheduler's roles: a burst is one copier's whole, so four bursts' copies are in
//: flight from four warps.
inline constexpr int kCopiers = 4;
//: FIXED by eight expanders of sixteen rows: at most eight sync groups.
inline constexpr int kGroups = 2 * kGroupWarps;
//: Every warp that reads a batch: the copiers, the expanders and the issuer.
inline constexpr int kReaders = kCopiers + kGroups + 1;

//: Ready once the copies have landed, filled once all eight expanders are accounted for (the
//: copier arrives for those not the tile's), released by the issuer after the last step.
struct BurstSlot {
  Signal ready, filled, released;
};

//: A lister's batch of tokens, handed over whole and freed by its last reader.
struct Batch {
  Signal listed, freed;
};

//: The burst slots, each with the burst it holds, and each lister's batches.
struct Stream {
  using Layout = plan::CarryLayout;
  BurstSlot slot[kBurstSlots];
  Batch batch[Layout::kListers][Layout::kBatches];
  std::uint32_t header[Layout::kListers][Layout::kBatches];
  std::uint32_t holds[kBurstSlots];
};

template <class Init>
__host__ __device__ inline void for_each_stream_handoff(Stream& stream, int thread, Init init) {
  if (thread < kBurstSlots) {
    init(stream.slot[thread].ready, ops::kBallotLanes);
    init(stream.slot[thread].filled, kGroups);
    init(stream.slot[thread].released, 1);
  }
  constexpr int kBatches = Stream::Layout::kBatches;
  if (thread < Stream::Layout::kListers * kBatches) {
    auto& batch = stream.batch[thread / kBatches][thread % kBatches];
    init(batch.listed, 1);
    init(batch.freed, kReaders);
  }
}

struct ControlBlock {
  Handoffs edges;
  using Layout = plan::CarryLayout;
  Signal reserved[(Layout::kControlBytes - sizeof(Handoffs) - sizeof(Stream)) / sizeof(Signal)];
  Stream stream;
};

static_assert(sizeof(ControlBlock) == plan::CarryLayout::kControlBytes);

using Header = Turn<plan::CarryLayout::kHeaders>;
using ReadTurn = Turn<plan::CarryLayout::kMinDepth>;
static_assert(kReadGroups == plan::CarryLayout::kReadSchedulers * plan::CarryLayout::kMinDepth);

//: Each header counts two writers and each read header its one scheduler; a header of either
//: kind is let go by every worker and the issuer, each once it has read it. A stage is filled by
//: the four lane quarters and returned by the issuer alone, as is the image and a partial block.
template <class Init>
__host__ __device__ inline void for_each_handoff(Handoffs& edges, plan::CarrySlot* slots,
                                                 plan::CarryReadSlot* groups, int thread,
                                                 Init init) {
  constexpr int kSlots = plan::CarryLayout::kStreams * plan::CarryLayout::kHeaders;
  if (thread < kSlots) {
    auto& slot = slots[thread];
    init(slot.header_ready, 2);
    init(slot.values_ready, 2 * ops::kBallotLanes);
    init(slot.released, kWorkers + 1);
  }
  if (thread < kReadGroups) {
    init(groups[thread].ids_ready, 1);
    init(groups[thread].released, kWorkers + 1);
  }
  const int i = thread - kSlots;
  if (i >= 0 && i < 2 * kFoldStages) {
    auto& stage = edges.ring[i / kFoldStages][i % kFoldStages];
    init(stage.ready, kGroupWarps);
    init(stage.released, 1);
  }
  if (i >= 0 && i < kPartials) {
    init(edges.partial[i].ready, 1);
    init(edges.partial[i].released, kGroupWarps);
  }
  if (i >= 0 && i < kSlabs) init(edges.captured[i], kGroupWarps);
  if (i == 0) init(edges.done, 1);
}

//: The image's two barriers count the cluster: every worker of every CTA stores into it, and
//: every CTA's issuer credits it.
template <class Init>
__host__ __device__ inline void for_each_image_handoff(Handoffs& edges, int members, Init init) {
  init(edges.image.ready, kWorkers * members);
  init(edges.image.released, members);
}

__device__ inline void init_handoffs(Handoffs& edges, plan::CarrySlot* slots,
                                     plan::CarryReadSlot* groups, int thread) {
  for_each_handoff(edges, slots, groups, thread, [](Signal& signal, int arrivals) {
    ops::mbar_init(ops::smem_addr(&signal), arrivals);
  });
}

//: A group's count of posts starts at zero: shared memory is not cleared at launch.
__device__ inline void init_stream(Stream& stream, int thread) {
  for_each_stream_handoff(stream, thread, [](Signal& signal, int arrivals) {
    ops::mbar_init(ops::smem_addr(&signal), arrivals);
  });
  if (thread < kBurstSlots) ops::store_shared_u32(ops::smem_addr(&stream.holds[thread]), ~0u);
}

__device__ inline void init_image_handoffs(Handoffs& edges, int members) {
  for_each_image_handoff(edges, members, [](Signal& signal, int arrivals) {
    ops::mbar_init(ops::smem_addr(&signal), arrivals);
  });
  ops::mbar_init_fence();
}

}  // namespace fsla::carry::blackwell
