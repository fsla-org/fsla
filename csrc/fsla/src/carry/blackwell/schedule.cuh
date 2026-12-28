// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Four independent producers. Each stream closes every phase, including empty ones.
#pragma once

#include "carry/blackwell/mask_supply.cuh"
#include "carry/blackwell/fold_schedule.cuh"

namespace fsla::carry::blackwell {

using Layout = plan::CarryBlock;

struct TeamStage {
  std::uint64_t done, read_done, digits[Layout::kStreamWarps];

  __device__ void initialize() {
    ops::mbar_init(ops::smem_addr(&done), 1);
    ops::mbar_init(ops::smem_addr(&read_done), 1);
    static_for<Layout::kStreamWarps>(
        [&](auto q) { ops::mbar_init(ops::smem_addr(&digits[q]), 1); });
  }
};

struct StateMap {
  unsigned fold_shift, read_shift, mask, read_mask;
  unsigned source_shift, peer_shift, extent, read_extent;

  template <int Levels, class Log>
  __host__ __device__ static StateMap of(const plan::CarryPlan& p, Log log) {
    StateMap out{};
    unsigned a = 0, b = 0, u = 0, v = 0;
    static_for<Levels>([&](auto i) {
      const unsigned x = p.fold.order[i], y = p.read.order[i], k = 8 * i;
      out.fold_shift |= a << (8 * x);
      out.read_shift |= b << (8 * y);
      out.mask |= unsigned(p.box[i] - 1) << k;
      out.read_mask |= unsigned(p.read_box[i] - 1) << k;
      a += log(p.box[x]);
      b += log(p.read_box[y]);
      const unsigned wb = log(p.box[i]), rb = log(p.read_box[i]), total = log(p.enclosing(i));
      out.extent |= wb << k;
      out.read_extent |= rb << k;
      out.source_shift |= u << k;
      out.peer_shift |= v << k;
      u += total - wb;
      v += total - rb;
    });
    return out;
  }

  //: Low coordinate bits index a private box. Higher bits in the enclosing
  //: box supply the source or destination rank, in physical level order.
  struct Target {
    unsigned peer, leaf;
  };

  template <int Levels>
  __host__ __device__ Target target(unsigned x, unsigned rank) const {
    Target out{};
    static_for<Levels>([&](auto i) {
      const auto field = [&](unsigned packed) { return (packed >> (8 * i)) & 255; };
      const auto f = field(mask), r = field(read_mask);
      const auto local = (x >> field(fold_shift)) & f;
      const auto high = ((rank >> field(source_shift)) << field(extent)) & r;
      out.leaf |= ((local | high) & r) << field(read_shift);
      out.peer |= (local >> field(read_extent)) << field(peer_shift);
    });
    return out;
  }

  template <int Levels>
  __host__ __device__ unsigned permute(unsigned x, unsigned target) const {
    unsigned result = 0;
    static_for<Levels>([&](auto i) {
      const unsigned off = 8 * i;
      const auto digit = (x >> ((fold_shift >> off) & 255)) & ((mask >> off) & 255);
      result |= digit << ((target >> off) & 255);
    });
    return result;
  }

  __host__ __device__ static constexpr unsigned channel(unsigned lane) {
    return 8 * ((lane >> 1) & 3) + 2 * (lane >> 3) + (lane & 1);
  }
};

//: The last reader in each CTA returns a credit to every source. A source
//: observes its local free barrier before overwriting any destination.
struct ImageCredit {
  Credit image;
  std::uint64_t retired;
  unsigned group, first_peer;

  __device__ void initialize(unsigned count, unsigned first) {
    group = count;
    first_peer = first;
    image.initialize(Layout::kWorkers + unsigned(count > 1), count > 1 ? count : Layout::kWorkers);
    ops::mbar_init(ops::smem_addr(&retired), Layout::kWorkers);
    if (count > 1) ops::mbar_expect_bytes(ops::smem_addr(&image.ready), {Layout::kImageBytes});
  }

  __device__ void reserve(unsigned version) {
    ops::mbar_wait_cluster(ops::smem_addr(&image.free), version ^ 1);
  }

  __device__ void acquire(unsigned version) {
    ops::mbar_wait_cluster(ops::smem_addr(&image.ready), version);
    ops::cluster_async_fence();
  }

  __device__ void release(unsigned version, unsigned worker, unsigned lane) {
    ops::after_tensor_handoff();
    const unsigned count = ops::warp_uniform(group);
    const auto credit = count == 1 ? ops::smem_addr(&image.free) : ops::smem_addr(&retired);
    ops::warp_sync();
    ops::mbar_arrive_if(credit, lane == 0);
    if (!worker && count > 1) {
      ops::mbar_wait_suspended(ops::smem_addr(&retired), version);

      //: Arm before granting reuse. The next send cannot precede the credit.
      ops::mbar_expect_bytes_if(ops::smem_addr(&image.ready), {Layout::kImageBytes}, lane == 0);
      ops::warp_sync();
      const unsigned peer = first_peer + (lane & (count - 1));
      const auto addr = ops::peer_addr(ops::smem_addr(&image.free), peer);
      ops::mbar_arrive_peer_if(addr, lane < count);
    }
  }
};

struct CarryPrefix {
  Shards<IdStage, Layout::kSchedulers> ids;
  PageRing ring;
  Shards<TeamStage, Layout::kSchedulers> stage;
  MaskBox traversal[2];
  StateMap mapping;
  plan::CarryRoute route;
  ImageCredit publication;
  unsigned tensor;
};

static_assert(sizeof(CarryPrefix) <= Layout::kPrefixBytes);
static_assert(sizeof(ResourceSlot<Delivery>) == Layout::kDeliveryBytes);

struct ReadProgram {
  ReadAssignment owner;
  unsigned first, tile_bits;

  __host__ __device__ constexpr unsigned begin(unsigned count) const {
    return owner.start(ReadStripe::count(count)) * ReadStripe::kRows;
  }

  __host__ __device__ constexpr unsigned end(unsigned count) const {
    const auto limit = owner.end(ReadStripe::count(count)) * ReadStripe::kRows;
    return limit < count ? limit : count;
  }

  __device__ void emit(PageWriter& writer, const IdStage& ids, uint4 counts, unsigned window,
                       unsigned start, unsigned width, unsigned capacity) const {
    const unsigned lane = writer.lane;
    const auto source = min(3u, lane);
    const auto n = member(counts, source);
    const unsigned cutoff = min(end(n), start + capacity);
    const unsigned size =
        (source < width && n != Layout::kWindow && cutoff > start) ? cutoff - start : 0;
    const unsigned count = ReadStripe::count(size);
    const unsigned limit = ops::lane_prefix_incl<4>(count);
    const auto total = ops::lane_broadcast(limit, 3);
#pragma unroll 1
    for (unsigned at = 0; at < total; at += 4) {
      const auto records = min(4u, total - at);
      const auto ordinal = at + min(lane, records - 1);
      const auto e0 = ops::lane_broadcast(limit, 0);
      const auto e1 = ops::lane_broadcast(limit, 1);
      const auto e2 = ops::lane_broadcast(limit, 2);
      const unsigned list = (ordinal >= e0) + (ordinal >= e1) + (ordinal >= e2);
      const auto local = ordinal - ops::lane_broadcast(limit - count, list);
      const auto stripe = ReadStripe::at(member(counts, list), start / Layout::kReadRows + local);
      const unsigned slot = lane / ReadStripe::kPackets, packet = lane % ReadStripe::kPackets;
      const auto offset =
          ops::lane_broadcast(IdStage::base(list, width) + local * Layout::kReadRows, slot);
      const auto packets = ops::lane_broadcast(stripe.packets, slot);
      writer.deliver(ids, stripe.encode(window, first + list, tile_bits, lane), records,
                     offset + 16 * packet, (slot < records) & (packet < packets));
    }
  }
};

struct Scheduler {
  CarryPrefix& arena;
  PageWriter writer;

  //: @region packet_extraction
  __device__ void produce(MaskBatch& batch, bool unrestricted, unsigned window, bool read,
                          FoldProgram fold, ReadProgram stripe, unsigned width) {
    auto& ids = arena.ids[writer.warp];
    WordRun runs[4];
    uint4 counts{};
    if (unrestricted) {
      counts = {Layout::kWindow, width > 1 ? Layout::kWindow : 0u, width > 2 ? Layout::kWindow : 0u,
                width > 3 ? Layout::kWindow : 0u};
    } else {
      counts = batch.index(runs);
    }

    unsigned extent = 0;
    static_for<4>([&](auto i) {
      const unsigned n = member(counts, i);
      const auto end = read ? stripe.end(n) : n;
      extent = max(extent, n == Layout::kWindow ? 0u : end);
    });
    const auto first = read ? stripe.begin(counts.x) : 0u;
    const auto capacity = IdStage::capacity(width);
#pragma unroll 1
    for (unsigned at = first; at < extent; at += capacity) {
      ids.clear(writer.lane);
      static_for<4>([&](auto i) {
        const auto n = member(counts, i);
        if (n != Layout::kWindow && n > at) {
          const unsigned end = read ? stripe.end(n) : n;
          WordRun local = runs[i];
          if (ops::lane_all(at != 0 || end != n || n > capacity))
            local = runs[i].slice(at, min(at + capacity, end));
          local.scatter(ids, i, width, writer.lane);
        }
      });
      ops::warp_sync();
      if (read)
        stripe.emit(writer, ids, counts, window, at, width, capacity);
      else
        fold.emit(writer, ids, counts, window, at, width, min(extent - at, capacity));
      ops::warp_sync();
    }

    if (read) {
      //: Fully consecutive stripes carry no payload. They never share an explicit reference.
#pragma unroll 1
      for (unsigned i = 0; i < width; ++i) {
        if (ops::lane_all(member(counts, i) == Layout::kWindow)) {
          const auto start = stripe.owner.start(Layout::kWindowStripes),
                     end = stripe.owner.end(Layout::kWindowStripes);
          const auto s = ReadStripe::at(Layout::kWindow, start + min(writer.lane, end - start - 1));
          writer.deliver(ids, s.encode(window, stripe.first + i, stripe.tile_bits, writer.lane),
                         end - start, 0, false);
        }
      }
    } else {
      const auto n = max(max(counts.x, counts.y), max(counts.z, counts.w));
      const auto start = (extent + 15) >> 4;
      if (n == Layout::kWindow && start < Layout::kWindowPackets)
        writer.deliver(ids, fold.run(counts, start, Layout::kWindowPackets - start).encode(window),
                       1, 0, false);
    }
  }

  //: @region mask_supply
  template <int Levels>
  __device__ void phase(const ScheduleInputs& args, FoldGeometry geometry, unsigned position) {
    const bool read = position % 2 == 0;
    if (!read && writer.warp >= arena.route.active) return;
    writer.reading = read;
    const unsigned window = position / 2;
    const auto& box = arena.traversal[read];
    const auto tiles = 1u << box.tile_bits;
    const auto assignment = ReadAssignment::of(tiles, args.terms, writer.warp);
    const auto width = read ? assignment.width : min(geometry.lists(), tiles);
    const auto limit = read ? tiles * args.terms : geometry.destinations();
    const auto step = read ? assignment.step : Layout::kSchedulers;
    unsigned at = read ? assignment.first : writer.warp;
    const MaskSupply supply{args, box, window * Layout::kMaskWords + 4 * writer.lane};
    const auto term = [&](unsigned i) { return read ? i >> box.tile_bits : args.terms; };
    const auto list = [&](unsigned i) { return read ? i : geometry.list(i, 0); };
    const bool full = window + 1 <= args.tokens / Layout::kWindow;
    const auto start = [&](unsigned i) { return supply.start<Levels>(term(i), list(i), width); };
    if (at < limit) {
      auto pending = start(at);
#pragma unroll 1
      for (; at < limit; at += step) {
        const bool identity = full && !pending.present;
        auto current = pending.intersect(args, supply.at, width);
        if (at + step < limit) pending = start(at + step);
        produce(current, identity, window, read, {geometry, at}, {assignment, at, box.tile_bits},
                width);
      }
    }
    writer.close();
  }
};

}  // namespace fsla::carry::blackwell
