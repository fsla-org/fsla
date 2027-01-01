// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One delivery credit covers the record and the IDs copied with it.
#pragma once

#include <cstddef>

#include "common/carry/packet.cuh"
#include "common/resource/credit.cuh"
#include "common/resource/stage.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"

namespace fsla::carry {

struct Delivery {
  InstructionBatch control;
  TokenPayload data;
};

using Page = resource::ResourceSlot<Delivery>;
using PageVisit = resource::Visit<plan::CarryBlock::kDeliveryDepth>;

struct PhaseRecord {
  uint4 address, control;
};

//: Per-team immutable launch facts, then the second producer-written
//: snapshot. Slot zero stays in the fixed control prefix.
struct WorkerScratch {
  PhaseRecord fold[plan::CarryBlock::kStreamWarps];
  PhaseRecord read[plan::CarryBlock::kStreamWarps];
  Page next;

  //: Forward tracks two pending transfers per rank. The scans use
  //: these same bytes for a persistent issue record.
  union {
    uint4 issue[4];
    std::uint64_t landing[plan::CarryBlock::kStreamWarps][2];
  };

  std::uint8_t padding[plan::CarryBlock::kScratchBytes - plan::CarryBlock::kPhaseBytes
                       - sizeof(Page) - sizeof(issue)];
};

static_assert(offsetof(WorkerScratch, next) == plan::CarryBlock::kPhaseBytes);
static_assert(sizeof(WorkerScratch) == plan::CarryBlock::kScratchBytes);

struct PageRing {
  Page first[plan::CarryBlock::kSchedulers];

  __device__ void initialize(WorkerScratch* scratch, unsigned thread,
                             unsigned readers = plan::CarryBlock::kStreamWarps) {
    if (thread < plan::CarryBlock::kSchedulers) {
      first[thread].credit.initialize(1, readers);
      scratch[thread].next.credit.initialize(1, readers);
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

  __host__ __device__ constexpr unsigned payload() const { return base + offsetof(Delivery, data); }

  __device__ void acquire() const { Page::acquire(base, visit.parity()); }

  __device__ void reserve() const { Page::reserve(base, visit.parity()); }

  __device__ void release(bool elected) {
    Page::release(base, elected);
    advance();
  }
};

struct PageWriter {
  PageCursor page;
  unsigned warp, lane;

  template <bool Packed = false>
  __device__ void publish(Instruction record, unsigned count, unsigned packets, unsigned slot) {
    const unsigned index = slot % InstructionBatch::kRuns;
    const auto head =
        make_uint4(count, packets, Packed ? record.work.y : 0u, Packed ? record.work.z : 0u);
    if constexpr (Packed) {
      const auto r = ReadRun::decode(record.work.x);
      auto one = [&](unsigned q) {
        const auto last = min(32u, max(r.last, q * 32) - q * 32);
        return (r.ref + 2 * q) | (last << 9) | (r.tile << 16) | ((r.repeats - 1) << 22);
      };
      record.work = {one(0), one(1), one(2), one(3)};
    }
    const auto line = page.base + sizeof(uint4) * index;
    ops::store_shared_u128_if(line + offsetof(InstructionBatch, work), record.work, slot < count);
    ops::store_shared_u128_if(page.base, head, lane == InstructionBatch::kActions - 1);
    ops::store_shared_u128_if(line + offsetof(InstructionBatch, operands), record.operands,
                              slot < count);
    Page::publish(page.base, lane);
    page.advance();
  }

  __device__ void close() {
    page.reserve();
    publish({}, 0, 0, 0);
  }

  template <bool Packed = false>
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
    publish<Packed>(record, count, mask, slot);
  }
};

struct Snapshot {
  unsigned record;

  __device__ unsigned field(unsigned run, unsigned column) const {
    return ops::lane_broadcast(record, InstructionBatch::index(run, column));
  }

  ops::SmemAddr payload;

  __device__ unsigned pair(unsigned column, unsigned index, bool live) const {
    return ops::load_shared_u32_if(payload + 4 * TokenPayload::word(column, index), live);
  }
};
}  // namespace fsla::carry
