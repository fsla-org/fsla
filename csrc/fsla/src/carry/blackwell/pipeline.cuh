// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Window handoffs with one end record per active stream and stub tensor bursts.
// See docs/guides/blackwell/carry.md for the lifetime of each reservation.
#pragma once

#include "carry/blackwell/handoff.cuh"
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

  template <int Size>
  __device__ bool expand(plan::CarrySlot& input, Header head, Exchange (&ring)[Size],
                         Turn<Size>& stage) const {
    auto& operand = ring[stage.index()];
    head.wait(input.header_ready);
    const bool last = ops::lane_all(input.count == 0);
    stage.acquire(operand.released);
    head.wait(input.routing_ready);
    ops::warp_sync();
    if (lane == 0) ops::mbar_arrive(ops::smem_addr(&operand.ready));
    stage.advance();
    return last;
  }

  //: @region publication
  template <class Publisher>
  __device__ void fold(const Publisher& state) const {
    state.enter();
    Turn<1> image{};
    FoldStage stage{};
    Writers sources{};
#pragma unroll 1
    for (int w = 0; w < windows; ++w) {
      image.acquire(edges.image.released);
      state.publish();
      ops::warp_sync();
      if (lane == 0) ops::mbar_arrive(ops::smem_addr(&edges.image.ready));
      image.advance();
      //: @region fold
      sources.begin(writers);
#pragma unroll 1
      do {
        const auto head = sources.turn();
        auto& record = slot(sources.stream, head);
        const bool last = expand(record, head, edges.fold, stage);
        sources.advance(last);
      } while (ops::lane_any(sources.pending != 0));
    }
    image.acquire(edges.image.released);
    state.exit();
  }

  //: @region readout
  __device__ void read() const {
    Header head{};
    ReadStage stage{};
#pragma unroll 1
    for (int w = 0; w < windows;) {
      w += expand(slot(kReader, head), head, edges.read, stage);
      head.advance();
    }
  }

  //: @region issue
  __device__ void issue() const {
    Turn<1> image{};
    Header head{};
    Writers sources{};
    FoldStage fold_stage{};
    ReadStage read_stage{};
    Bank bank{};
    bool prefer_read = false;
#pragma unroll 1
    for (int w = 0; w < windows; ++w) {
      image.wait(edges.image.ready);
      sources.begin(writers);
      bool pending = true;
#pragma unroll 1
      while (sources.pending || pending) {
        auto& f = edges.fold[fold_stage.index()];
        auto& r = edges.read[read_stage.index()];
        auto& output = edges.output[bank.index()];
        const auto writer = sources.turn();
        auto& input = slot(sources.stream, writer);
        const bool can_fold =
            sources.pending && fold_stage.ready(f.ready) && writer.ready(input.values_ready);
        const bool can_read =
            pending && read_stage.ready(r.ready) && bank.available(output.released);
        if (can_read && (prefer_read || !can_fold)) {
          pending = slot(kReader, head).count != 0;
          head.advance();
          ops::mbar_arrive(ops::smem_addr(&r.released));
          ops::mbar_arrive(ops::smem_addr(&output.ready));
          read_stage.advance();
          bank.advance();
          prefer_read = false;
        } else if (can_fold) {
          sources.advance(input.count == 0);
          ops::mbar_arrive(ops::smem_addr(&f.released));
          ops::mbar_arrive(ops::smem_addr(&input.released));
          fold_stage.advance();
          prefer_read = true;
        }
      }
      ops::mbar_arrive(ops::smem_addr(&edges.image.released));
      image.advance();
    }
  }

  //: @region extraction
  __device__ void drain() const {
    Header head{};
    Bank bank{};
#pragma unroll 1
    for (int w = 0; w < windows;) {
      auto& output = edges.output[bank.index()];
      bank.wait(output.ready);
      w += ops::lane_all(slot(kReader, head).count == 0);
      ops::warp_sync();
      if (lane == 0) {
        ops::mbar_arrive(ops::smem_addr(&output.released));
        ops::mbar_arrive(ops::smem_addr(&slot(kReader, head).released));
      }
      bank.advance();
      head.advance();
    }
  }
};

}  // namespace fsla::carry::blackwell
