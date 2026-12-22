// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Read groups: up to 64 (token, term) rows of one job, listed for the workers and the issuer.
// See docs/guides/blackwell/carry.md for the lifetime of each reservation.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "carry/blackwell/handoff.cuh"
#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/list.cuh"
#include "carry/blackwell/storage.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"

namespace fsla::carry::blackwell {

inline constexpr int kListers = plan::CarryLayout::kReadSchedulers;

//: Jobs go to the schedulers in turn. With fewer jobs than schedulers a job's mask words are split.
struct ReadJobs {
  unsigned first, part, parts;

  __host__ __device__ static ReadJobs assign(unsigned scheduler, unsigned jobs, int lane) {
    const ops::WarpQuotient divide{lane};
    const unsigned part = divide(scheduler, jobs);
    const unsigned first = scheduler - part * jobs;
    const unsigned parts = 1 + divide(kListers - 1 - first, jobs);
    return {first, part, parts};
  }

  __host__ __device__ constexpr bool owns(unsigned lane) const {
    return ((lane + 1) * parts - 1) / ops::kBallotLanes == part;
  }
};

//: The group's job, its count and whether it ends its scheduler's part of the window, one word.
struct GroupTag {
  //: FIXED by the tag's fields: the job below bit 16, the count from zero through 64 above it.
  static constexpr unsigned kCountAt = 16, kCountMask = 127, kLastAt = 31;
  unsigned job, count;
  bool last;

  __host__ __device__ constexpr unsigned pack() const {
    return job | (count << kCountAt) | (static_cast<unsigned>(last) << kLastAt);
  }

  __host__ __device__ static constexpr GroupTag unpack(unsigned word) {
    return {word & ((1u << kCountAt) - 1), (word >> kCountAt) & kCountMask, (word >> kLastAt) != 0};
  }
};

static_assert(plan::CarryLayout::kGroupRows <= GroupTag::kCountMask);

//: The issuer and the workers walk the schedulers' rings alike: in turn over the schedulers that
//: have not ended the window, each group's header saying whether it ends its scheduler.
struct Readers {
  //: FIXED by a turn's sequence staying under three laps of its ring.
  static constexpr unsigned kBits = 3;
  static constexpr unsigned kField = (1u << kBits) - 1;
  static_assert(3 * plan::CarryLayout::kMinDepth <= (1 << kBits) && kListers == 3);
  unsigned turns, pending, at;

  __host__ __device__ constexpr void begin() {
    pending = (1u << kListers) - 1;
    at = 0;
  }

  __host__ __device__ constexpr ReadTurn turn() const { return {(turns >> (kBits * at)) & kField}; }

  __host__ __device__ constexpr unsigned slot() const {
    return at * plan::CarryLayout::kMinDepth + turn().index();
  }

  //: Bit i of the rotation is scheduler at + 1 + i.
  __host__ __device__ constexpr void advance(bool last) {
    auto next = turn();
    next.advance();
    turns = (turns & ~(kField << (kBits * at))) | (next.sequence << (kBits * at));
    if (last) pending &= ~(1u << at);
    const unsigned rotated = ((pending | (pending << kListers)) >> (at + 1)) & 7u;
    const unsigned step = (rotated & 1u) ? 1u : ((rotated & 2u) ? 2u : 3u);
    at = at + step >= kListers ? at + step - kListers : at + step;
  }
};

//: A scheduler lists its jobs' tokens page by page into groups of one job, a ring of its own.
template <class Bt, int Depth, int Share, int Window>
struct ReadLists {
  using S = Storage<Bt, Depth, Share>;
  using L = Listing<Depth, Window, true>;
  static constexpr int kPages = Window / plan::CarryLayout::kPage;
  static constexpr unsigned kRows = plan::CarryLayout::kGroupRows;
  const L& list;
  plan::CarryReadSlot* slots;
  unsigned first;
  int lane;

  //: One lane writes the header and arrives, behind the warp's stores of the group's rows.
  __device__ void publish(ReadTurn turn, GroupTag tag) const {
    auto& slot = slots[turn.index()];
    ops::store_shared_u32_if(ops::smem_addr(slot.tag), tag.pack(), lane == 0);
    ops::warp_sync();
    if (!lane) ops::mbar_arrive(ops::smem_addr(&slot.ids_ready));
  }

  //: A job's pages of one window fill its groups; the words of the page two ahead are fetched
  //: before the current page is compacted. The scheduler's final group of a window ends it there,
  //: empty or not.
  //: @region read_lists
  __device__ void write(int windows, int pages, unsigned scheduler) const {
    typename L::template Schedule<1> schedule;
    schedule.prepare(list, 1);
    const unsigned jobs = list.tiles * list.read_terms;
    const auto part = ReadJobs::assign(scheduler, jobs, lane);
    const unsigned select = part.owns(lane) ? ~0u : 0u;
    const auto ticket = [&](int page, unsigned job) {
      return Ticket{page, int(job & (list.tiles - 1)), int(job >> bits(list.tiles))};
    };
    ReadTurn turn{};
#pragma unroll 1
    for (int w = 0; w < windows; ++w) {
      const int begin = w * kPages;
      const int end = min(begin + kPages, pages);

      struct Step {
        int page;
        unsigned job;
      };

      const auto follow = [&](Step s) {
        const bool closes = s.page + 1 == end;
        return Step{closes ? begin : s.page + 1, s.job + (closes ? kListers : 0u)};
      };
      unsigned count = 0;
      bool reserved = false;
      Step at{begin, part.first};
      Step one = follow(at), two = follow(one);
      auto held = schedule.fetch(list, ticket(at.page, at.job)).entry[0];
      auto near = held;
      if (ops::lane_any(one.job < jobs))
        near = schedule.fetch(list, ticket(one.page, one.job)).entry[0];
#pragma unroll 1
      do {
        const unsigned here = at.job;
        const unsigned origin = at.page * plan::CarryLayout::kPage;
        unsigned mask = ops::reverse_bits(held.intersect() & select);
        const bool closes = at.page + 1 == end;
        const unsigned job = one.job;
        auto far = near;
        if (ops::lane_any(two.job < jobs))
          far = schedule.fetch(list, ticket(two.page, two.job)).entry[0];
        held = near;
        near = far;
        at = one;
        one = two;
        two = follow(two);
        bool more;
#pragma unroll 1
        do {
          if (ops::lane_all(!reserved)) turn.acquire(slots[turn.index()].released);
          reserved = true;
          const auto ids = S::group_ids(first + turn.index());
          ops::warp_sync();
          count += compact(mask, origin, lane, kRows - count, ids + 4 * count);
          ops::warp_sync();
          more = ops::lane_any(mask != 0);
          const bool final = closes && !more && job >= jobs;
          if (ops::lane_all(final || (count != 0 && (count == kRows || (closes && !more))))) {
            publish(turn, {here, count, final});
            turn.advance();
            count = 0;
            reserved = false;
          }
        } while (more);
      } while (ops::lane_any(at.job < jobs));
    }
  }

  __device__ static void produce(const Arguments& args, unsigned block, plan::CarryReadSlot* groups,
                                 int windows, int pages, unsigned scheduler, int lane) {
    const auto box = Box<Depth>::at(args.grid, *args.record, block).read_view();
    const auto list = L::open(args, box, lane);
    const unsigned first = scheduler * plan::CarryLayout::kMinDepth;
    ReadLists{list, groups + first, first, lane}.write(windows, pages, scheduler);
  }
};

}  // namespace fsla::carry::blackwell
