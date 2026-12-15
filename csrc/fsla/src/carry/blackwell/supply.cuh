// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One stream owns its list, header and ring cursor (docs/guides/blackwell/carry.md).
#pragma once

#include "carry/blackwell/gather.cuh"
#include "carry/blackwell/list.cuh"
#include "carry/blackwell/queue.cuh"
#include "carry/blackwell/storage.cuh"

namespace fsla::carry::blackwell {

template <class Bt, int Depth, int Share, int Window, bool Read>
struct Supply {
  using S = Storage<Bt, Depth, Share>;
  using L = Listing<Depth, Window, Read>;
  L list;
  plan::CarrySlot* slots;
  Stream planes;
  Queue queue;
  int capacity, batch, count;
  ops::SmemAddr indices;
  unsigned first_row;
  unsigned first_tile;
  int lines;

  Frame<Read> frame;

  __device__ unsigned wrap(unsigned unit) const {
    return unit < static_cast<unsigned>(capacity) ? unit : unit - capacity;
  }

  //: @region supply_header
  template <bool Empty>
  __device__ void publish(int window, bool last) {
    if constexpr (Empty) queue.reserve(slots, 0);
    auto& record = slots[queue.producer.index()];
    const unsigned lane = list.lane;
    const auto extent = FrameExtent{frame.steps, last}.pack();
    const unsigned origin = queue.cursor | extent;
    ops::store_shared_u64_if(ops::smem_addr(&record.window), window, frame.units, lane == 0);
    ops::store_shared_u64_if(ops::smem_addr(&record.origin), origin, frame.commands, lane == 1);
    ops::store_shared_u32_if(ops::smem_addr(record.stripe) + 4 * lane, frame.stripe | extent,
                             lane < kGroupWarps);
    ops::warp_sync();
    if (lane == 0) ops::mbar_arrive(ops::smem_addr(&record.header_ready));
    if constexpr (Empty)
      ops::mbar_arrive(ops::smem_addr(&record.routing_ready));
    else
      ops::mbar_arrive_landed(ops::smem_addr(&record.routing_ready));
    if constexpr (!Read) {
      if (lane == 0) {
        const auto values = ops::smem_addr(&record.values_ready);
        if constexpr (Empty)
          ops::mbar_arrive(values);
        else
          ops::mbar_expect_bytes(values, ops::ByteCount{frame.units * S::kValueBytes});
      }
    }
    queue.post(frame.units, capacity);
    frame = {};
  }

  __device__ void stage(Ticket ticket, Digits digits, unsigned unit, unsigned id, int live) const {
    const unsigned lane = list.lane;
    if constexpr (Read) {
      const unsigned at = wrap(unit + lane / S::kUnit);
      const auto dst = S::payload(planes.tokens + (at * S::kUnit + lane % S::kUnit) * 4);
      ops::store_shared_u32_if(dst, id, list.lane < live);
    }
    const Gather<Bt, Depth, Share, Window, Read> copy{list,       planes, first_row,
                                                      first_tile, lines,  capacity};
    const auto& record = slots[queue.producer.index()];
    copy.stage(ticket.window, digits, unit, id, live, ops::smem_addr(&record.values_ready));
  }

  //: Reserve the whole prefix before any transfer. No later reservation is needed for a release.
  __device__ void submit(Ticket ticket, Digits digits) {
    const unsigned row = ticket.tile * list.span;
    const unsigned size = Queue::units(count);
    if (ops::lane_any(!frame.accepts(row, size, capacity))) publish<false>(ticket.window, false);
    queue.reserve(slots, frame.units + size);
    const auto unit = wrap(queue.cursor + frame.units);
    ops::warp_sync();
    const auto src = indices + 4 * list.lane;
    const auto low = ops::load_shared_u32_if(src, list.lane < count);
    stage(ticket, digits, unit, low, count);
    if (ops::lane_any(count > 32)) {
      const auto high = ops::load_shared_u32_if(src + 128, list.lane + 32 < count);
      stage(ticket, digits, wrap(unit + 2), high, count - 32);
    }
    ops::warp_sync();
    frame.append(row, list.span, unit, count, capacity, list.lane);
    count = 0;
  }

  //: @region compaction
  __device__ void append(Ticket ticket, Digits digits, unsigned mask, bool last) {
    const int base = ticket.head * Window + list.lane * 32;
#pragma unroll 1
    do {
#pragma unroll 1
      while (const auto vote = ops::lane_ballot(mask && count < batch)) {
        const auto round = Round::place(count, batch, ops::bit_count(vote & ops::lanes_below()),
                                        ops::bit_count(vote), mask != 0);
        const int id = base + ops::lowest_set_raw(mask);
        ops::store_shared_u32_if(indices + 4 * round.rank, id, round.take);
        if (round.take) mask &= mask - 1;
        count = round.count;
      }
      if (ops::lane_all(count == batch || (ticket.head + 1 == list.heads && count != 0)))
        submit(ticket, digits);
    } while (ops::lane_any(mask != 0));
    if (ops::lane_all(last)) {
      if (ops::lane_any(frame.units != 0))
        publish<false>(ticket.window, true);
      else
        publish<true>(ticket.window, true);
    }
  }

  //: @region listing
  __device__ void run(int windows, int first, int stride) {
    const int run = Read ? 1 : min(list.tiles >> (stride - 1), max(1, 64 >> bits(list.span)));
    first *= run;
    Ticket ticket{0, first, 0};
    auto held = list.load(ticket);
#pragma unroll 1
    do {
      auto next = ticket;
      const bool last = next.advance(list.heads, stride, list.tiles, first, run);
      const auto mask = held.intersect();
      const auto digits = held.digits;
      held = list.load(next);
      append(ticket, digits, mask, last);
      ticket = next;
    } while (ops::lane_any(ticket.window < windows));
  }

  __device__ static void produce(const Arguments& args, unsigned block, plan::CarrySlot* slots,
                                 int stream, int windows, int writers, int lane) {
    static_assert(S::kLayout.leaves() / S::kUnit <= 2 * ops::kBallotLanes);
    const auto box = Box<Depth>::at(args.grid, *args.record, block);
    const auto& rings = args.record->rings;
    const auto planes = S::stream(rings, args.record->fold.lines, args.record->read.lines, stream);
    const int units = Read ? rings.reader_units : rings.writer_units[stream];
    const unsigned tiles = static_cast<unsigned>(args.tokens) / 64;
    const unsigned base = box.head * tiles * (Read ? args.group : 1);
    Supply supply{L::open(args, box, lane),
                  slots + stream * plan::CarryLayout::kHeaders,
                  planes,
                  {{}, {}, 0, 0, units},
                  units,
                  Read ? 64 : rings.writer_batch,
                  0,
                  ops::smem_addr(S::Tiles::template get<Controls>()->indices[stream]),
                  args.batch.first(box.head, args.tokens),
                  base,
                  Read ? args.record->read.lines : args.record->fold.lines,
                  {}};
    supply.run(windows, Read ? 0 : stream, Read ? 1 : writers);
  }
};

}  // namespace fsla::carry::blackwell
