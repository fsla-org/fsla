// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Window handoffs with one end record per active stream and independent tensor bursts.
// See docs/guides/blackwell/carry.md for the lifetime of each reservation.
#pragma once

#include "carry/blackwell/expand.cuh"
#include "carry/blackwell/handoff.cuh"
#include "carry/blackwell/issue.cuh"
#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/state.cuh"
#include "carry/blackwell/supply.cuh"
#include "common/atoms/warp.cuh"

namespace fsla::carry::blackwell {

struct Pipeline {
  Handoffs& edges;
  plan::CarrySlot* slots;
  int windows, writers, lane;

  __device__ plan::CarrySlot& slot(int stream, Header turn) const {
    return slots[stream * plan::CarryLayout::kHeaders + turn.index()];
  }

  __device__ void signal(Signal& edge) const {
    ops::warp_sync();
    if (lane == 0) ops::mbar_arrive(ops::smem_addr(&edge));
  }

  //: Commit even the empty group at the tail so the previous bank always waits to depth one.
  template <class Publisher, class Producer>
  __device__ void fold(const Publisher& state, const Producer& producer, unsigned window) const {
    producer.initialize();
    state.enter();
    Turn<1> image{};
    FoldStage stage{};
    Writers sources{};
    const unsigned span = producer.map.span;
#pragma unroll 1
    for (int w = 0; w < windows; ++w) {
      //: @region publication
      image.acquire(edges.image.released);
      state.publish();
      signal(edges.image.ready);
      image.advance();
      sources.begin(writers);
      typename Producer::Packet held{};
      bool prior = false;
      unsigned offset = 0, token = 0;
      Stripe tag{};
      //: @region fold
      const auto advance = [&](auto bank) {
        constexpr int next = decltype(bank)::value;
        constexpr int current = 1 - next;
        const bool fresh = offset == 0;
        const bool fetch = !fresh || sources.pending != 0;
        typename Producer::Packet ahead{};
        if (ops::lane_all(fetch)) {
          if (ops::lane_all(fresh)) {
            const auto head = sources.turn();
            auto& record = slot(sources.stream, head);
            head.wait(record.header_ready);
            tag = Stripe::unpack(record.stripe[producer.rank]);
            const auto ids = Producer::S::ids(tag.stream, tag.start);
            token = w * window + ops::load_shared_u32_if(ids + lane * 4, lane < tag.count);
            sources.advance(tag.last, tag.more);
          }
          ahead = producer.template fetch<next>(tag.row + offset, tag.count, token);
          offset = (offset + 64) & (span - 1);
        }
        ops::stage_commit();
        if (ops::lane_all(prior)) {
          ops::stage_wait<1>();
          ops::warp_sync();
          auto& operand = edges.fold[stage.index()];
          if (current == 0 || span < kM) stage.acquire(operand.released);
          if (ops::lane_any(held.count != 0)) {
            ops::after_tensor_handoff();
            producer.template fill<current>(held, stage.index() * kBurst);
          }
          if (current == 1 || span < kM) {
            signal(operand.ready);
            stage.advance();
          }
        }
        prior = fetch;
        held = ahead;
        return fetch;
      };
#pragma unroll 1
      while (advance(std::integral_constant<int, 0>{})
             && advance(std::integral_constant<int, 1>{})) {
      }
    }
    image.acquire(edges.image.released);
    state.exit();
  }
};

}  // namespace fsla::carry::blackwell
