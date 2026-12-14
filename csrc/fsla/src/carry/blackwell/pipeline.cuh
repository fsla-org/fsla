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

  //: A burst stays inside one slab and one batch. A marker still consumes one generation.
  template <bool Read, class Producer, int Depth>
  __device__ bool expand(const Producer& producer, plan::CarrySlot& record, Header head,
                         Exchange* ring, Turn<Depth>& stage, int side) const {
    head.wait(record.header_ready);
    const auto input = producer.load(record, side);
    const unsigned span = producer.map.span;
    const unsigned blocks = Read ? 1 : max(1u, span >> 7);
    const unsigned steps = Read ? span >> 4 : record.origin >> 8;
    const unsigned live = Read ? steps : (input.count + 15u) >> 4;
    const bool last = ops::lane_all(record.units == 0);
    const unsigned group = Read ? side * Depth : 0;
    head.wait(record.routing_ready);

    unsigned block = 0, k = 0;
#pragma unroll 1
    do {
      const auto index = group + stage.index();
      auto& operand = ring[index];
      stage.acquire(operand.released);
      if (ops::lane_all(input.count && k < live)) {
        ops::after_tensor_handoff();
        const unsigned step = stage.index() * kBurst;
        const bool pair = ops::lane_all(k + 1 < live);
        if constexpr (Read) {
          producer.fill(input, input.tile + 16 * k, 0, side, step, pair);
        } else {
          const auto row = (input.tile & ~63u) + block * kM;
          producer.fill(input, row, k, (row >> 6) & 1, step, pair);
          if (ops::lane_all(span >= kM)) producer.fill(input, row + 64, k, 1, step, pair);
        }
        ops::tensor_writes_done();
        ops::before_tensor_handoff();
      }
      ops::warp_sync();
      if (lane == 0) ops::mbar_arrive(ops::smem_addr(&operand.ready));
      stage.advance();
      k += kBurst;
      if (k >= steps) {
        ++block;
        k = 0;
      }
    } while (ops::lane_any(!last && block < blocks));
    return last;
  }

  //: @region publication
  template <class Publisher, class Producer>
  __device__ void fold(const Publisher& state, const Producer& producer) const {
    producer.initialize();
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
        const bool last = expand<false>(producer, record, head, edges.fold, stage, sources.stream);
        sources.advance(last);
      } while (ops::lane_any(sources.pending != 0));
    }
    image.acquire(edges.image.released);
    state.exit();
  }

  //: @region readout
  template <class Producer>
  __device__ void read(const Producer& producer) const {
    producer.initialize();
    Header head{};
    ReadStages stages{};
    Bank bank{};
#pragma unroll 1
    for (int w = 0; w < windows;) {
      auto stage = stages.at(bank.index());
      w += expand<true>(producer, slot(kReader, head), head, edges.read, stage, bank.index());
      stages.save(bank.index(), stage);
      bank.advance();
      head.advance();
    }
  }

  //: @region issue
  template <class Scheduler>
  __device__ void issue(const Scheduler& tensor) const {
    Turn<1> image{};
    Header head{};
    Writers sources{};
    FoldStage fold_stage{};
    ReadStages stages{};
    FoldBurst fold{};
    ReadBurst read{};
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
        auto read_stage = stages.at(bank.index());
        auto& r = edges.read[bank.index() * kReadStages + read_stage.index()];
        auto& output = edges.output[bank.index()];
        const auto writer = sources.turn();
        auto& input = slot(sources.stream, writer);
        const bool begin = fold.k == 0 && fold.block == 0;
        const bool can_fold = sources.pending && fold_stage.ready(f.ready)
                              && (!begin || writer.ready(input.values_ready));
        const bool can_read = pending && (prefer_read || !can_fold) && read_stage.ready(r.ready)
                              && (read.k != 0 || bank.available(output.released));
        if (can_read) {
          ops::after_tensor_handoff();
          if (read.k == 0) {
            read.open(slot(kReader, head));
            pending = read.units != 0;
          }
          if (pending) tensor.read(read, read_stage.index() * kBurst, bank.index());
          ops::commit_tensor(ops::smem_addr(&r.released));
          read_stage.advance();
          stages.save(bank.index(), read_stage);
          read.k += kBurst;
          if (!pending || read.k >= tensor.runs) {
            read.k = 0;
            head.advance();
            ops::commit_tensor(ops::smem_addr(&output.ready));
            bank.advance();
          }
          prefer_read = false;
        } else if (can_fold) {
          ops::after_tensor_handoff();
          if (begin) fold.open(input);
          if (fold.units) tensor.fold(fold, fold_stage.index() * kBurst, sources.stream);
          ops::commit_tensor(ops::smem_addr(&f.released));
          fold_stage.advance();
          if (!fold.units || fold.advance(tensor.slabs)) {
            sources.advance(!fold.units);
            ops::commit_tensor(ops::smem_addr(&input.released));
          }
          prefer_read = true;
        }
      }
      ops::commit_tensor(ops::smem_addr(&edges.image.released));
      image.advance();
    }
  }

  //: @region extraction
  template <class Consumer>
  __device__ void drain(const Consumer& consumer) const {
    Header head{};
    Bank bank{};
#pragma unroll 1
    for (int w = 0; w < windows;) {
      auto& output = edges.output[bank.index()];
      bank.wait(output.ready);
      w += ops::lane_all(consumer.extract(bank, output, slot(kReader, head)));
      bank.advance();
      head.advance();
    }
  }
};

}  // namespace fsla::carry::blackwell
