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
  int capacity, batch, count, low, high;
  unsigned first_row;
  unsigned first_tile;
  int lines;

  __device__ unsigned position(unsigned offset) const {
    const unsigned index = queue.cursor * S::kUnit + offset;
    const unsigned size = capacity * S::kUnit;
    return index < size ? index : index - size;
  }

  //: @region supply_header
  template <bool End>
  __device__ void submit(Ticket ticket, Digits digits) {
    queue.reserve(slots, count);
    auto& record = slots[queue.producer.index()];
    const int lane = list.lane;
    if constexpr (Read && !End) {
      const auto tokens = S::payload(planes.tokens);
      ops::store_shared_u32_if(tokens + 4 * position(lane), low, lane < count);
      ops::store_shared_u32_if(tokens + 4 * position(32 + lane), high, lane + 32 < count);
    }
    ops::store_shared_u64_if(ops::smem_addr(&record.tile), ticket.tile * list.span, ticket.window,
                             lane == 0);
    ops::store_shared_u64_if(ops::smem_addr(&record.start), queue.cursor, count, lane == 1);
    ops::warp_sync();
    const bool leader = lane == 0;
    const auto values = ops::smem_addr(&record.values_ready);
    if (leader) ops::mbar_arrive(ops::smem_addr(&record.header_ready));
    if constexpr (End) {
      ops::mbar_arrive(ops::smem_addr(&record.routing_ready));
      if constexpr (!Read) {
        if (leader) ops::mbar_arrive(values);
      }
    } else {
      const Gather<Bt, Depth, Share, Window, Read> copy{list,       planes, first_row,
                                                        first_tile, lines,  capacity};
      copy.stage(ticket.window, digits, queue.cursor, low, count, values);
      if (ops::lane_any(count > 32))
        copy.stage(ticket.window, digits, position(32) / S::kUnit, high, count - 32, values);
      ops::mbar_arrive_landed(ops::smem_addr(&record.routing_ready));
      if constexpr (!Read) {
        if (leader)
          ops::mbar_expect_bytes(
              values, ops::ByteCount{static_cast<unsigned>(Queue::units(count) * S::kValueBytes)});
      }
    }
    queue.post(count, capacity);
    count = 0;
  }

  //: @region compaction
  __device__ void append(Ticket ticket, Digits digits, unsigned mask, bool last) {
    const auto positions = List::make(mask);
    int first = 0;
#pragma unroll 1
    do {
      if (ops::lane_any(first < positions.total)) {
        const int offset = first - count + list.lane;
        const int id = ticket.head * Window;
        const int a = id + positions.select(offset);
        if (list.lane >= count) low = a;
        const int take = min(batch - count, positions.total - first);
        if (ops::lane_any(count + take > 32)) {
          const int b = id + positions.select(offset + 32);
          if (list.lane + 32 >= count) high = b;
        }
        first += take;
        count += take;
      }
      if (ops::lane_all(count == batch || (ticket.head + 1 == list.heads && count != 0)))
        submit<false>(ticket, digits);
    } while (ops::lane_any(first < positions.total));
    if (ops::lane_all(last)) submit<true>(ticket, digits);
  }

  //: @region listing
  __device__ void run(int windows, int first, int stride) {
    Ticket ticket{0, first, 0};
    auto held = list.load(ticket);
#pragma unroll 1
    do {
      auto next = ticket;
      const bool last = next.advance(list.heads, stride, list.tiles, first);
      const auto mask = held.intersect(list.valid(ticket.window));
      const auto digits = held.digits;
      held = list.load(next);
      append(ticket, digits, mask, last);
      ticket = next;
    } while (ops::lane_any(ticket.window < windows));
  }

  __device__ static void produce(const Arguments& args, unsigned block, plan::CarrySlot* slots,
                                 int stream, int windows, int writers, int lane) {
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
                  0,
                  0,
                  args.batch.first(box.head, args.tokens),
                  base,
                  Read ? args.record->read.lines : args.record->fold.lines};
    //: The stream's bounds and offsets stay fixed across every generation of the header ring.
#pragma unroll 1
    for (int i = 0; i < plan::CarryLayout::kHeaders; ++i) {
      auto& slot = supply.slots[i];
      ops::store_shared_u64_if(ops::smem_addr(&slot.capacity), units, planes.routes, lane == 0);
      ops::store_shared_u64_if(ops::smem_addr(&slot.values), planes.values, planes.scales,
                               lane == 1);
    }
    ops::warp_sync();
    supply.run(windows, Read ? 0 : stream, Read ? 1 : writers);
  }
};

}  // namespace fsla::carry::blackwell
