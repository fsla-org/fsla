// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One delivery credit covers the record and the IDs copied with it.
#pragma once

#include "carry/blackwell/packet.cuh"
#include "carry/blackwell/resource.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"

namespace fsla::carry::blackwell {

struct Delivery {
  InstructionBatch control;
  TokenPayload data;
};

struct PageRing {
  static constexpr unsigned kStreams = plan::CarryBlock::kSchedulers;
  SharedResource<Delivery, kStreams, plan::CarryBlock::kDeliveryDepth> stream;

  static_assert(plan::CarryBlock::kDeliveryDepth == 1);

  __device__ void initialize(unsigned thread) {
    stream.initialize(thread, 1, plan::CarryBlock::kStreamWarps);
  }
};

struct PageWriter {
  PageRing& ring;
  unsigned warp, lane;
  Visit<plan::CarryBlock::kDeliveryDepth> page_visit;

  __device__ void publish(Instruction record, unsigned count, unsigned packets, unsigned slot) {
    auto& page = ring.stream.at(warp, page_visit).storage.control;
    const unsigned index = slot % InstructionBatch::kRuns;
    ops::store_shared_u128_if(ops::smem_addr(&page.work[index]), record.work, slot < count);
    ops::store_shared_u128_if(ops::smem_addr(&page.header), make_uint4(count, packets, 0, 0),
                              lane == InstructionBatch::kActions - 1);
    ops::store_shared_u128_if(ops::smem_addr(&page.operands[index]), record.operands, slot < count);
    ring.stream.at(warp, page_visit).credit.ready.publish(lane);
    page_visit.advance();
  }

  __device__ void close() {
    ring.stream.at(warp, page_visit).reserve(page_visit.parity());
    publish({}, 0, 0, 0);
  }

  //: The next packet is private until the previous reader returns this slot.
  __device__ void deliver(const IdStage& stage, Instruction record, unsigned count, unsigned offset,
                          bool live, unsigned slot) {
    const auto src = ops::smem_addr(stage.ids) + 2 * (live ? offset : 0);
    const auto lo = ops::snapshot_shared_if(src, live);
    const auto hi = ops::snapshot_shared_if(src + 16, live);
    const auto mask = ops::lane_ballot(live);
    auto& payload = ring.stream.at(warp, page_visit).reserve(page_visit.parity()).data;
    ops::store_shared_u128_if(ops::smem_addr(&payload.lines[TokenPayload::line(lane, 0)]), lo,
                              live);
    ops::store_shared_u128_if(ops::smem_addr(&payload.lines[TokenPayload::line(lane, 1)]), hi,
                              live);
    publish(record, count, mask, slot);
  }
};
}  // namespace fsla::carry::blackwell
