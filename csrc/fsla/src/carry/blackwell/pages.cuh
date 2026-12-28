// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One delivery credit covers the record and the IDs copied with it.
#pragma once

#include <cstddef>

#include "carry/blackwell/packet.cuh"
#include "carry/blackwell/resource.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"

namespace fsla::carry::blackwell {

struct Delivery {
  InstructionBatch control;
  TokenPayload data;
};

using Page = ResourceSlot<Delivery>;
using PageVisit = Visit<plan::CarryBlock::kDeliveryDepth>;

struct PhaseRecord {
  uint4 address, control;
};

//: Per-team immutable launch facts, then the second producer-written
//: snapshot. Slot zero stays in the fixed control prefix.
struct WorkerScratch {
  PhaseRecord fold[plan::CarryBlock::kStreamWarps];
  PhaseRecord read[plan::CarryBlock::kStreamWarps];
  Page next;
  std::uint8_t
      padding[plan::CarryBlock::kScratchBytes - plan::CarryBlock::kPhaseBytes - sizeof(Page)];
};

static_assert(offsetof(WorkerScratch, next) == plan::CarryBlock::kPhaseBytes);
static_assert(sizeof(WorkerScratch) == plan::CarryBlock::kScratchBytes);

struct PageRing {
  Page first[plan::CarryBlock::kSchedulers];

  __device__ void initialize(WorkerScratch* scratch, unsigned thread) {
    if (thread < plan::CarryBlock::kSchedulers) {
      first[thread].credit.initialize(1, plan::CarryBlock::kStreamWarps);
      scratch[thread].next.credit.initialize(1, plan::CarryBlock::kStreamWarps);
    }
  }
};

//: Two nonadjacent slots. Carry the current shared address through the
//: visit, including release, so neither endpoint reconstructs a pointer.
struct PageCursor {
  ops::SmemAddr base;
  unsigned flip;
  PageVisit visit{};

  __host__ __device__ static constexpr PageCursor bind(unsigned first, unsigned second) {
    static_assert(plan::CarryBlock::kDeliveryDepth == 2);
    return {first, first ^ second};
  }

  __host__ __device__ constexpr void advance() {
    base ^= flip;
    visit.advance();
  }

  __host__ __device__ constexpr unsigned ready() const {
    return base + offsetof(Page, credit) + offsetof(Credit, ready);
  }

  __host__ __device__ constexpr unsigned free() const {
    return base + offsetof(Page, credit) + offsetof(Credit, free);
  }

  __host__ __device__ constexpr unsigned payload() const { return base + offsetof(Delivery, data); }

  __device__ void acquire() const { ops::mbar_wait_suspended(ready(), visit.parity()); }

  __device__ void reserve() const { ops::mbar_wait_suspended(free(), visit.parity() ^ 1); }

  __device__ void release(bool elected) {
    ops::warp_sync();
    ops::mbar_arrive_if(free(), elected);
    advance();
  }
};

struct PageWriter {
  PageCursor page;
  unsigned warp, lane;

  __device__ void publish(Instruction record, unsigned count, unsigned packets, unsigned slot) {
    const unsigned index = slot % InstructionBatch::kRuns;
    const auto line = page.base + sizeof(uint4) * index;
    ops::store_shared_u128_if(line + offsetof(InstructionBatch, work), record.work, slot < count);
    ops::store_shared_u128_if(page.base, make_uint4(count, packets, 0, 0),
                              lane == InstructionBatch::kActions - 1);
    ops::store_shared_u128_if(line + offsetof(InstructionBatch, operands), record.operands,
                              slot < count);
    ops::publish_fence();
    ops::warp_sync();
    ops::mbar_arrive_if(page.ready(), lane == 0);
    page.advance();
  }

  __device__ void close() {
    page.reserve();
    publish({}, 0, 0, 0);
  }

  __device__ void deliver(const IdStage& stage, Instruction record, unsigned count, unsigned offset,
                          bool live, unsigned slot) {
    const auto src = ops::smem_addr(stage.ids) + 2 * (live ? offset : 0);
    const auto lo = ops::snapshot_shared_if(src, live);
    const auto hi = ops::snapshot_shared_if(src + 16, live);
    const auto mask = ops::lane_ballot(live);
    const auto dest = page.payload() + sizeof(uint4) * TokenPayload::line(lane, 0);
    page.reserve();
    ops::store_shared_u128_if(dest, lo, live);
    ops::store_shared_u128_if(page.payload() + sizeof(uint4) * TokenPayload::line(lane, 1), hi,
                              live);
    publish(record, count, mask, slot);
  }
};
}  // namespace fsla::carry::blackwell
