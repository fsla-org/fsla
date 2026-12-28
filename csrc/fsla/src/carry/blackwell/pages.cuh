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

  //: Readers from different queues can share a fold snapshot. A single
  //: physical free credit covers both phases, each with its own ready epoch.
  static_assert(plan::CarryBlock::kDeliveryDepth == 1);
  Ready fold_ready[kStreams];

  __device__ Ready& ready(unsigned owner, bool reading) {
    return reading ? stream.slots[owner][0].credit.ready : fold_ready[owner];
  }

  __device__ void initialize(unsigned thread) {
    stream.initialize(thread, 1, 2 * plan::CarryBlock::kStreamWarps);
    if (thread < kStreams) ops::mbar_init(ops::smem_addr(&fold_ready[thread]), 1);
  }
};

struct PageWriter {
  PageRing& ring;
  unsigned warp, lane;
  bool reading = false;
  Visit<plan::CarryBlock::kDeliveryDepth> page_visit;

  __device__ void publish(uint4 record, unsigned count, unsigned packets) {
    auto& page = ring.stream.at(warp, page_visit).storage.control;
    ops::store_shared_u128_if(ops::smem_addr(&page.instruction[lane]), record, lane < count);
    ops::store_shared_u128_if(ops::smem_addr(&page.header), make_uint4(count, packets, 0, 0),
                              lane == InstructionBatch::kActions - 1);
    ring.ready(warp, reading).publish(lane);
    page_visit.advance();
  }

  __device__ void close() {
    ring.stream.at(warp, page_visit).reserve(page_visit.parity());
    publish({}, 0, 0);
  }

  //: The next packet is private until the previous reader returns this slot.
  __device__ void deliver(const IdStage& stage, uint4 record, unsigned count, unsigned offset,
                          bool live) {
    const auto src = ops::smem_addr(stage.ids) + 2 * (live ? offset : 0);
    const auto lo = ops::snapshot_shared_if(src, live);
    const auto hi = ops::snapshot_shared_if(src + 16, live);
    const auto mask = ops::lane_ballot(live);
    auto& payload = ring.stream.at(warp, page_visit).reserve(page_visit.parity()).data;
    ops::store_shared_u128_if(ops::smem_addr(&payload.lines[TokenPayload::line(lane, 0)]), lo,
                              live);
    ops::store_shared_u128_if(ops::smem_addr(&payload.lines[TokenPayload::line(lane, 1)]), hi,
                              live);
    publish(record, count, mask);
  }
};
}  // namespace fsla::carry::blackwell
