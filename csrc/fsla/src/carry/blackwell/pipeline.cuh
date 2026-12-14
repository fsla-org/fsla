// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Window handoffs with one end record per active stream and stub tensor bursts.
// See docs/guides/blackwell/carry.md for the lifetime of each reservation.
#pragma once

#include "carry/blackwell/handoff.cuh"
#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/state.cuh"
#include "common/atoms/warp.cuh"

namespace fsla::carry::blackwell {

struct Pipeline {
  Handoffs& edges;
  plan::CarrySlot* slots;
  int windows, writers, lane;

  __device__ plan::CarrySlot& slot(int stream, Header turn) const {
    return slots[stream * plan::CarryLayout::kHeaders + turn.index()];
  }

  //: @region supply
  __device__ void supply(int stream) const {
    if (lane != 0 || (stream != kReader && stream >= writers)) return;
    Header head{};
#pragma unroll 1
    for (int w = 0; w < windows; ++w) {
      auto& record = slot(stream, head);
      head.acquire(record.released);
      record.window = w;
      record.count = 0;
      ops::mbar_arrive(ops::smem_addr(&record.header_ready));
      ops::mbar_arrive(ops::smem_addr(&record.routing_ready));
      if (stream != kReader) ops::mbar_arrive(ops::smem_addr(&record.values_ready));
      head.advance();
    }
  }

  template <int Size>
  __device__ void expand(plan::CarrySlot& input, Header head, Exchange (&ring)[Size],
                         Turn<Size>& stage) const {
    auto& operand = ring[stage.index()];
    head.wait(input.header_ready);
    stage.acquire(operand.released);
    head.wait(input.routing_ready);
    ops::warp_sync();
    if (lane == 0) ops::mbar_arrive(ops::smem_addr(&operand.ready));
    stage.advance();
  }

  //: @region publication
  template <class Publisher>
  __device__ void fold(const Publisher& state) const {
    state.enter();
    Turn<1> image{};
    FoldStage stage{};
    Header head{};
#pragma unroll 1
    for (int w = 0; w < windows; ++w) {
      image.acquire(edges.image.released);
      state.publish();
      ops::warp_sync();
      if (lane == 0) ops::mbar_arrive(ops::smem_addr(&edges.image.ready));
      image.advance();
      //: @region fold
#pragma unroll 1
      for (int stream = 0; stream < writers; ++stream)
        expand(slot(stream, head), head, edges.fold, stage);
      head.advance();
    }
    image.acquire(edges.image.released);
    state.exit();
  }

  //: @region readout
  __device__ void read() const {
    Header head{};
    ReadStage stage{};
#pragma unroll 1
    for (int w = 0; w < windows; ++w) {
      expand(slot(kReader, head), head, edges.read, stage);
      head.advance();
    }
  }

  //: @region issue
  __device__ void issue() const {
    Turn<1> image{};
    Header head{};
    FoldStage fold_stage{};
    ReadStage read_stage{};
    Bank bank{};
    bool prefer_read = false;
#pragma unroll 1
    for (int w = 0; w < windows; ++w) {
      image.wait(edges.image.ready);
      int stream = 0;
      bool pending = true;
#pragma unroll 1
      while (stream < writers || pending) {
        auto& f = edges.fold[fold_stage.index()];
        auto& r = edges.read[read_stage.index()];
        auto& output = edges.output[bank.index()];
        const bool can_fold = stream < writers && fold_stage.ready(f.ready)
                              && head.ready(slot(stream, head).values_ready);
        const bool can_read =
            pending && read_stage.ready(r.ready) && bank.available(output.released);
        if (can_read && (prefer_read || !can_fold)) {
          ops::mbar_arrive(ops::smem_addr(&r.released));
          ops::mbar_arrive(ops::smem_addr(&output.ready));
          read_stage.advance();
          bank.advance();
          pending = false;
          prefer_read = false;
        } else if (can_fold) {
          ops::mbar_arrive(ops::smem_addr(&f.released));
          ops::mbar_arrive(ops::smem_addr(&slot(stream, head).released));
          fold_stage.advance();
          ++stream;
          prefer_read = true;
        }
      }
      ops::mbar_arrive(ops::smem_addr(&edges.image.released));
      image.advance();
      head.advance();
    }
  }

  //: @region extraction
  __device__ void drain() const {
    Header head{};
    Bank bank{};
#pragma unroll 1
    for (int w = 0; w < windows; ++w) {
      auto& output = edges.output[bank.index()];
      bank.wait(output.ready);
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
