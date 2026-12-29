// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Four independent producers. Each stream closes every phase, including empty ones.
#pragma once

#include "carry/blackwell/mask_supply.cuh"
#include "carry/blackwell/fold_schedule.cuh"

namespace fsla::carry::blackwell {

using Layout = plan::CarryBlock;

struct TeamStage {
  std::uint64_t done[2], read_done, digits[Layout::kStreamWarps];

  __device__ void initialize() {
    static_for<2>([&](auto i) { ops::mbar_init(ops::smem_addr(&done[i]), 1); });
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
      out.mask |= unsigned(p.fold_box[i] - 1) << k;
      out.read_mask |= unsigned(p.read_box[i] - 1) << k;
      a += log(p.fold_box[x]);
      b += log(p.read_box[y]);
      const unsigned wb = log(p.fold_box[i]), rb = log(p.read_box[i]), total = log(p.enclosing(i));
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

  __device__ void initialize(unsigned count, unsigned first, unsigned image_bytes,
                             unsigned workers) {
    group = count;
    first_peer = first;
    const auto readers = workers * Layout::kStreamWarps;
    image.initialize(Layout::kWorkers + unsigned(count > 1), count > 1 ? count : readers);
    ops::mbar_init(ops::smem_addr(&retired), readers);
    if (count > 1) ops::mbar_expect_bytes(ops::smem_addr(&image.ready), {image_bytes});
  }

  __device__ void reserve(unsigned version) {
    ops::mbar_wait_cluster(ops::smem_addr(&image.free), version ^ 1);
  }

  __device__ void acquire(unsigned version) {
    ops::mbar_wait_cluster(ops::smem_addr(&image.ready), version);
    ops::cluster_async_fence();
  }

  __device__ void release(unsigned version, unsigned worker, unsigned lane, unsigned image_bytes) {
    ops::after_tensor_handoff();
    const unsigned count = ops::warp_uniform(group);
    const auto credit = count == 1 ? ops::smem_addr(&image.free) : ops::smem_addr(&retired);
    ops::warp_sync();
    ops::mbar_arrive_if(credit, lane == 0);
    if (!worker && count > 1) {
      ops::mbar_wait_suspended(ops::smem_addr(&retired), version);

      //: Arm before granting reuse. The next send cannot precede the credit.
      ops::mbar_expect_bytes_if(ops::smem_addr(&image.ready), {image_bytes}, lane == 0);
      ops::warp_sync();
      const unsigned peer = first_peer + (lane & (count - 1));
      const auto addr = ops::peer_addr(ops::smem_addr(&image.free), peer);
      ops::mbar_arrive_peer_if(addr, lane < count);
    }
  }
};

//: Read capture consumes bits 3..7 of each origin. The selectors carry
//: the low three bits, leaving room for the landing lifetime.
struct ReadLanding {
  //: FIXED by the unused low bit of the eight-byte origin encoding.
  static constexpr unsigned kResident = 1;
  //: FIXED by the five high bits of each byte in the packed origin word.
  static constexpr unsigned kOrigin = 0xf8f8f8f8u;

  __host__ __device__ static constexpr unsigned encode(unsigned x, unsigned previous, bool first) {
    const bool same = ((x ^ previous) & 0xf0f0f0f0u) == 0;
    return (x & kOrigin) | ((!first && same) ? kResident : 0);
  }

  __host__ __device__ static constexpr bool starts(unsigned x) { return !(x & kResident); }
};

//: The leading vector is last. All other selectors are in product
//: order. A rank can consume the constant prefix without permuting bytes.
template <int Levels>
__host__ __device__ uint4 read_entry(const MaskBox& box, unsigned list, unsigned offset,
                                     unsigned band) {
  using Projection = DigitProjection<Levels, 16>;
  const auto x = Projection::origin(box, offset, list);
  const auto prev = offset ? Projection::origin(box, offset - band, list) : 0;
  const unsigned head = ReadLanding::encode(x, prev, !offset);
  const auto widths = box.ordered(box.extent_shift);
  const auto shifts = box.ordered(box.digit_shift);
  const auto lead = widths >> (8 * (Levels - 1));
  unsigned spec[3]{};
  static_for<Levels - 1>([&](auto i) {
    const unsigned shift = (shifts >> (8 * i)) & 255;
    const unsigned mask = (1u << ((widths >> (8 * i)) & 255)) - 1;
    const unsigned start = (x >> (8 * i)) & 255;
    static_for<8>([&](auto j) {
      const unsigned k = j << lead;
      if (k < band) spec[i] |= ((start + ((k >> shift) & mask)) & 7) << (4 * j);
    });
  });
  return {head, spec[0], spec[1], spec[2]};
}

//: Two workers alternate on a single result. Arrival from all four
//: ranks advances the turn. Only a closing worker reads the close word.
struct StripeTurn {
  static constexpr unsigned kPairs = Layout::kSchedulers / 2;
  std::uint64_t barrier;
  unsigned closed;

  struct Pass {
    unsigned next;
    bool signal, finished;
  };

  __host__ __device__ static constexpr Pass close(unsigned side, unsigned state) {
    if (!side) return state == 2 ? Pass{0, false, true} : Pass{1, true, false};
    return state == 1 ? Pass{2, true, true} : Pass{0, true, false};
  }

  __device__ void initialize() {
    closed = 0;
    ops::mbar_init(ops::smem_addr(&barrier), Layout::kStreamWarps);
  }

  __device__ static void acquire(ops::SmemAddr gate, unsigned previous) {
    ops::mbar_wait_suspended(gate, previous);
    ops::after_tensor_handoff();
  }

  __device__ static void release(ops::SmemAddr gate, unsigned lane) {
    ops::warp_sync();
    ops::mbar_arrive_if(gate, lane == 0);
  }

  //: All prior real turns have been released before the team's close
  //: rendezvous. One warp can supply all four arrivals for an empty turn.
  __device__ void finish(unsigned side, unsigned lane) {
    const auto gate = ops::smem_addr(&barrier);
    const auto word = ops::smem_addr(&closed);
#pragma unroll 1
    for (;;) {
      acquire(gate, side ^ 1);
      const auto state = ops::warp_uniform(ops::load_shared_u32_if(word, lane == 0));
      const auto pass = close(side, state);
      ops::store_shared_u32_if(word, pass.next, lane == 0);
      ops::warp_sync();
      if (pass.signal) ops::mbar_arrive_if(gate, lane < Layout::kStreamWarps);
      if (pass.finished) return;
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
  unsigned tensor, value_origin;
  DigitLayout layouts[2], paired_fold;
  uint4 bands[64];
  unsigned descriptors[64];
  uint4 fold_origins[16];
  Shards<StripeTurn, StripeTurn::kPairs> turns;
};

static_assert(sizeof(CarryPrefix) <= Layout::kPrefixBytes);
static_assert(sizeof(ResourceSlot<Delivery>) == Layout::kDeliveryBytes);

template <unsigned Rows>
struct ReadProgram {
  using Stripe = ReadStripe<Rows>;
  ReadAssignment owner;
  unsigned first, tile_bits, origin, output, band_shift;
  const uint4* bands;

  __host__ __device__ constexpr unsigned begin(unsigned count) const {
    return owner.start(Stripe::count(count)) * Rows;
  }

  __host__ __device__ constexpr unsigned end(unsigned count) const {
    const auto limit = owner.end(Stripe::count(count)) * Rows;
    return limit < count ? limit : count;
  }

  __device__ Instruction record(ReadRun run, bool live) const {
    const unsigned x =
        ops::load_shared_u32_if(ops::smem_addr(bands) + 16 * (run.tile << band_shift), live);
    return {{run.encode(), origin, output, x & ReadLanding::kOrigin},
            {x & 240u, (x >> 8) & 240u, (x >> 16) & 240u, (x >> 24) & 240u}};
  }

  __device__ void identity(PageWriter& writer, const IdStage& ids, unsigned list) const {
    constexpr unsigned stripes = Layout::kWindow / Rows;
    const auto begin = owner.start(stripes);
    const auto end = owner.end(stripes);
    const auto tile = (first + list) & ((1u << tile_bits) - 1);
    auto ins = record(Stripe::identity(tile, begin, end), writer.lane == 0);
#pragma unroll 1
    for (unsigned at = begin; at < end; at += Stripe::kRepeats) {
      ins.work.x = Stripe::identity(tile, at, end).encode();
      writer.deliver(ids, ins, 1, 0, false, writer.lane);
    }
  }

  __device__ void emit(PageWriter& writer, const IdStage& ids, uint4 counts, unsigned start,
                       unsigned width, unsigned capacity) const {
    const unsigned lane = writer.lane;
    const auto source = min(3u, lane);
    const auto n = member(counts, source);
    const auto cutoff = min(end(n), start + capacity);
    const unsigned size =
        source < width && n != Layout::kWindow && cutoff > start ? cutoff - start : 0;
    const auto count = Stripe::count(size);
    const unsigned limit = ops::lane_prefix_incl<4>(count);
    const unsigned total = ops::warp_uniform(ops::lane_broadcast(limit, 3));
    const auto e0 = ops::lane_broadcast(limit, 0);
    const auto e1 = ops::lane_broadcast(limit, 1);
    const auto e2 = ops::lane_broadcast(limit, 2);
#pragma unroll 1
    for (unsigned at = 0; at < total; at += Stripe::kCapacity) {
      const auto run =
          Stripe::clip((first + source) & ((1u << tile_bits) - 1), size, limit - count, limit, at);
      const bool present = lane < width && run.repeats != 0;
      const auto mask = ops::lane_ballot(present);
      const unsigned slot =
          present ? ops::bit_count(mask & ((1u << lane) - 1)) : InstructionBatch::kRuns;
      const auto ordinal = min(at + lane / Stripe::kPackets, total - 1);
      const auto list = (ordinal >= e0) + (ordinal >= e1) + (ordinal >= e2);
      const auto local = ordinal - ops::lane_broadcast(limit - count, list);
      const auto packet = lane % Stripe::kPackets;
      const auto offset = local * Rows + 16 * packet;
      const auto length = ops::lane_broadcast(size, list);
      const auto ins = record(run, present);
      writer.deliver(ids, ins, ops::bit_count(mask), IdStage::base(list, width) + offset,
                     lane / Stripe::kPackets < Stripe::kCapacity
                         && at + lane / Stripe::kPackets < total && offset < length,
                     slot);
    }
  }
};

struct Scheduler {
  CarryPrefix& arena;
  PageWriter writer;

  //: @region packet_extraction
  template <unsigned Rows>
  __device__ void produce(MaskBatch& batch, bool unrestricted, unsigned origin, bool read,
                          FoldProgram fold, ReadProgram<Rows> stripe, unsigned width) {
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
        stripe.emit(writer, ids, counts, at, width, capacity);
      else
        fold.emit(writer, ids, counts, origin, at, width, min(extent - at, capacity));
      ops::warp_sync();
    }

    if (read) {
      //: Fully consecutive stripes carry no payload. They never share an explicit reference.
#pragma unroll 1
      for (unsigned i = 0; i < width; ++i) {
        if (ops::lane_all(member(counts, i) == Layout::kWindow)) {
          stripe.identity(writer, ids, i);
        }
      }
    } else {
      const auto n = max(max(counts.x, counts.y), max(counts.z, counts.w));
      const auto start = (extent + 15) >> 4;
      if (n == Layout::kWindow && start < Layout::kWindowPackets)
        writer.deliver(
            ids,
            {fold.run(counts, start, Layout::kWindowPackets - start).encode(origin), fold.origins},
            1, 0, false, writer.lane);
    }
  }

  //: @region mask_supply
  template <int Levels>
  __device__ void phase(const ScheduleInputs& args, FoldGeometry geometry, unsigned position,
                        unsigned local, unsigned workers) {
    const bool read = position % 2 != 0;
    constexpr unsigned rows = Layout::kReadRows;
    const unsigned window = position / 2;
    const auto& box = arena.traversal[read];
    const auto tiles = 1u << box.tile_bits;
    const auto assignment = ReadAssignment::of(tiles, args.terms, local, workers);
    const auto width = read ? assignment.width : min(geometry.lists(), tiles);
    const auto limit = read ? tiles * args.terms : geometry.destinations();
    const auto step = read ? assignment.step : workers;
    unsigned at = read ? assignment.first : local;
    const unsigned y = box.writer * args.tokens + window * Layout::kWindow;
    const MaskSupply supply{args, box, window * Layout::kMaskWords + 4 * writer.lane};
    const auto term = [&](unsigned i) { return read ? i >> box.tile_bits : args.terms; };
    const auto list = [&](unsigned i) { return read ? i : geometry.list(i, 0); };
    const bool full = window + 1 <= args.tokens / Layout::kWindow;
    if (at < limit) {
      const auto key = box.common_bits<Levels>(width);
      auto pending = supply.start<Levels>(term(at), list(at), width, {}, false);
#pragma unroll 1
      for (; at < limit; at += step) {
        const bool identity = full && !pending.present;
        auto current = pending.intersect(args, supply.at, width);
        if (at + step < limit) {
          const unsigned next = at + step;
          const bool reuse = term(at) == term(next) && !((list(at) ^ list(next)) & key);
          pending = supply.start<Levels>(term(next), list(next), width, pending, reuse);
        }
        const auto origins = read ? uint4{} : arena.fold_origins[at];
        const auto source =
            (box.writer * args.terms + term(at)) * args.tokens + window * Layout::kWindow;
        const unsigned shift = ops::last_set(arena.route.read) - ops::last_set(arena.route.band);
        produce<rows>(current, identity, y, read, {geometry, at, origins},
                      {assignment, at, box.tile_bits, source, y, shift, arena.bands}, width);
      }
    }
    writer.close();
  }
};

}  // namespace fsla::carry::blackwell
