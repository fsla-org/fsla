// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A pair of warps per writer stream (docs/guides/blackwell/carry.md).
#pragma once

#include "carry/blackwell/gather.cuh"
#include "carry/blackwell/queue.cuh"

namespace fsla::carry::blackwell {

template <class Bt, int Depth, int Share, int Window>
struct Supply {
  using S = Storage<Bt, Depth, Share>;
  using L = Listing<Depth, Window, false>;
  using Schedule = typename L::template Schedule<2>;
  using Masks = typename Schedule::Group;
  Gather<Bt, Depth, Share, Window> copy;
  plan::CarrySlot* slots;
  Queue queue;
  unsigned member;

  //: @region writer_destination
  __device__ void destination(unsigned window, unsigned tile, Destination group, bool end,
                              bool last, const Masks& held) {
    const auto& list = copy.list;
    const unsigned lane = list.lane;
    unsigned masks[2];
    static_for<2>([&](auto i) {
      masks[i] = member + 2 * i < group.lists ? ops::reverse_bits(held.entry[i].intersect()) : 0;
    });
    const auto row = tile * list.span;
    const auto rank = (lane - ((row & 63u) >> 4)) >> (bits(list.span) - 4);
    bool residual;
#pragma unroll 1
    do {
      queue.reserve(slots);
      auto& slot = slots[queue.producer.index()];
      unsigned counts[2];
      const auto unit = [&](unsigned i) { return queue.cursor + i * group.units; };
      static_for<2>([&](auto i) {
        const auto index = member + 2 * i;
        counts[i] =
            compact(masks[i], lane, group.units * S::kUnit, S::ids(copy.stream, unit(index)));
      });
      residual = ops::lane_any(ops::pair_pending(1 + copy.stream, (masks[0] | masks[1]) != 0));
      const unsigned count = rank < group.lists ? (rank < 2 ? counts[0] : counts[1]) : 0;
      const Stripe stripe{
          row & ~63u, unit(rank & (group.lists - 1)), count, last && !residual, !end || residual,
          copy.stream};
      ops::store_shared_u32_if(ops::smem_addr(slot.stripe) + lane * 4, stripe.pack(),
                               lane < kGroupWarps && (rank & 1) == member);
      ops::warp_sync();
      if (!lane) ops::mbar_arrive(ops::smem_addr(&slot.header_ready));
      //: @region value_strips
      static_for<2>([&](auto i) {
        if (ops::lane_any(counts[i] != 0)) copy.values(unit(member + 2 * i), counts[i], window);
      });
      ops::mbar_arrive_landed(ops::smem_addr(&slot.values_ready));
      queue.advance();
    } while (residual);
  }

  __device__ void write(int windows, int stream, int writers, unsigned capacity) {
    const auto& list = copy.list;
    const unsigned run = min(list.tiles >> (writers - 1),
                             max(1, static_cast<int>(Destination::kRows) >> bits(list.span)));
    const auto group = Destination::make(run, capacity);
    queue = Queue::make(group.width());
    const auto first = stream * run;
    unsigned tile = first;
    int window = 0;
    Schedule schedule;
    schedule.prepare(list, group.lists, member);
    auto held = schedule.fetch(list, {window, static_cast<int>(tile), 0});
#pragma unroll 1
    do {
      const bool end = ((tile + group.lists) & (run - 1)) == 0;
      const auto next = tile + group.lists + (end ? (writers - 1) * run : 0);
      const bool last = next >= list.tiles;
      const auto next_tile = last ? first : next;
      const auto next_window = window + last;
      const auto ahead = schedule.fetch(list, {next_window, static_cast<int>(next_tile), 0});
      destination(window, tile, group, end, last, held);
      held = ahead;
      tile = next_tile;
      window = next_window;
    } while (ops::lane_any(window < windows));
  }

  __device__ static void produce(const Arguments& args, unsigned block, plan::CarrySlot* slots,
                                 unsigned stream, int windows, int writers, int lane,
                                 unsigned member) {
    const auto box = Box<Depth>::at(args.grid, *args.record, block);
    const auto& rings = args.record->rings;
    const auto list = L::open(args, box, lane);
    const unsigned offset = stream * rings.writer_units[0];
    Supply supply{{list, stream, args.batch.first(box.head, args.tokens), offset},
                  slots + stream * plan::CarryLayout::kHeaders,
                  {},
                  member};
    supply.write(windows, stream, writers, rings.writer_units[stream]);
  }
};

}  // namespace fsla::carry::blackwell
