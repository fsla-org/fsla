// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Four independent producers. Each stream closes every phase, including empty ones.
#pragma once

#include <type_traits>

#include "carry/blackwell/inputs.cuh"
#include "common/carry/scan.cuh"
#include "common/carry/read_schedule.cuh"
#include "common/carry/publication.cuh"
#include "common/carry/state_map.cuh"
#include "common/resource/shard.cuh"
#include "common/resource/turn.cuh"
#include "common/carry/fold_schedule.cuh"

namespace fsla::carry::blackwell {

using Layout = plan::CarryBlock;

//: Each stream alternates two nonadjacent, 16-byte aligned pages.
//: A halfword holds a word offset relative to the arena, with parity
//: in bit zero and stream side in bit one. Only the retired page flips.
struct PagePair {
  unsigned value;

  __host__ __device__ static constexpr PagePair bind(unsigned first, unsigned second,
                                                     unsigned side) {
    static_assert(Layout::kDeliveryDepth == 2 && Layout::kReadTeams == 2);
    static_assert(Layout::kRequiredBytes <= 4 * (1u << 16) && alignof(Page) >= 16);
    return {(first >> 2) | (second << 14) | side * 0x20002u};
  }

  __host__ __device__ constexpr unsigned address(unsigned base) const {
    return base + 4 * (value & 0xfffc);
  }

  __host__ __device__ constexpr unsigned parity() const { return value & 1; }

  __host__ __device__ constexpr unsigned stream() const { return value & 2; }

  __host__ __device__ constexpr void advance() {
    value = ((value >> 16) | (value << 16)) ^ (1u << 16);
  }
};

struct TeamStage {
  std::uint64_t done[2], read_done, digits[Layout::kStreamWarps];

  __device__ void initialize() {
    static_for<2>([&](auto i) { ops::mbar_init(ops::smem_addr(&done[i]), 1); });
    ops::mbar_init(ops::smem_addr(&read_done), 1);
    static_for<Layout::kStreamWarps>(
        [&](auto q) { ops::mbar_init(ops::smem_addr(&digits[q]), 1); });
  }
};

using StripeTurn = resource::TensorTurn<Layout::kStreamWarps>;
inline constexpr unsigned kTurnPairs = Layout::kSchedulers / 2;

//: A landing has one TMA writer and one rank that captures the projected digits.
//: Input completions wrap within a stripe. A separate result credit
//: advances once per stripe, after the final input has been issued.
struct alignas(16) ReadEdges {
  resource::Credit raw[Layout::kStreamWarps][6];
  std::uint64_t consumed;
  resource::Credit result;

  __device__ void initialize(unsigned rank) {
    static_for<6>([&](auto i) { raw[rank][i].initialize(1, 1); });
    if (!rank) {
      ops::mbar_init(ops::smem_addr(&consumed), 1);
      result.initialize(1, Layout::kStreamWarps);
    }
  }
};

struct CarryPrefix {
  resource::Shards<IdStage, Layout::kSchedulers> ids;
  PageRing ring;
  resource::Shards<TeamStage, Layout::kSchedulers> stage;
  MaskBox traversal[2];
  StateMap mapping;
  plan::CarryRoute route;
  ImageCredit publication;
  unsigned tensor, value_origin;
  DigitLayout layouts[2], paired_fold;
  uint4 bands[64];

  union {
    unsigned descriptors[64];
    plan::ScanLayout scan;
  };

  uint4 fold_origins[16];
  resource::Shards<StripeTurn, kTurnPairs> turns;
  ReadEdges readers[Layout::kReadTeams];
};

static_assert(sizeof(CarryPrefix) <= Layout::kPrefixBytes);
static_assert(sizeof(Page) == Layout::kDeliveryBytes);

struct alignas(16) ServiceEdges {
  resource::Credit raw[6], scale[2];
  unsigned product[2][16];
};

inline constexpr unsigned kServiceOffset = Layout::kCoordinates * Layout::kWorkers;
static_assert(Layout::Forward::kRoleWarps * sizeof(ServiceEdges) + kServiceOffset
              <= Layout::kControlBytes);

__device__ inline ServiceEdges& service_edges(CarryPrefix& arena, unsigned team, unsigned rank) {
  auto* p = reinterpret_cast<ServiceEdges*>(reinterpret_cast<unsigned char*>(&arena)
                                            + FoldTiles::kSelectors + kServiceOffset);
  return p[team * 4 + rank];
}

struct Scheduler {
  CarryPrefix& arena;
  PageWriter writer;

  //: @region packet_extraction
  template <unsigned Rows, bool Gradient>
  __device__ void produce(MaskBatch& batch, bool unrestricted, unsigned origin, bool read,
                          FoldProgram fold, ReadProgram<Rows, Gradient> stripe, unsigned width) {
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
  template <int Levels, bool Reverse = false, class Inputs>
  __device__ void phase(const Inputs& args, FoldGeometry geometry, unsigned position,
                        unsigned local, unsigned workers) {
    const bool read = position % 2 != 0;
    constexpr unsigned rows = Layout::kReadRows;
    const unsigned window = position / 2;
    const auto& box = arena.traversal[read];
    const auto tiles = 1u << box.tile_bits;
    const unsigned terms = Reverse ? 1u : args.terms;
    const unsigned supplies = Reverse && !read ? args.terms : 1u;
    const auto assignment = ReadAssignment::of(tiles, terms, local, workers);
    const auto width = read ? assignment.width : min(geometry.lists(), tiles);
    const auto limit = read ? tiles * terms : geometry.destinations();
    const auto step = read ? assignment.step : workers;
    unsigned at = read ? assignment.first : local;
    const unsigned y = box.writer * args.tokens + window * Layout::kWindow;
    const MaskSupply<Inputs> supply{args, box, window * Layout::kMaskWords + 4 * writer.lane};
    const auto term = [&](unsigned i, unsigned g) {
      if constexpr (Reverse) return read ? args.terms : g;
      return read ? i >> box.tile_bits : args.terms;
    };
    const auto list = [&](unsigned i) { return read ? i : geometry.list(i, 0); };

    constexpr bool gradient = !std::is_same_v<Inputs, ScheduleInputs>;
    unsigned valid = args.tokens;
    if constexpr (gradient) {
      if (read || Reverse) valid = args.logical;
    }
    const bool full = window + 1 <= valid / Layout::kWindow;
    if (at < limit) {
      const auto key = box.common_bits<Levels>(width);
      auto pending = supply.template start<Levels>(term(at, 0), list(at), width, {}, false);
      unsigned g = 0;
#pragma unroll 1
      while (at < limit) {
        const bool identity = full && !pending.present;
        auto current = pending.intersect(MaskLimit{valid}, supply.at, width);
        const unsigned next_g = g + 1 < supplies ? g + 1 : 0;
        const unsigned next = next_g ? at : at + step;
        if (next < limit) {
          const bool reuse = term(at, g) == term(next, next_g) && !((list(at) ^ list(next)) & key);
          pending =
              supply.template start<Levels>(term(next, next_g), list(next), width, pending, reuse);
        }
        const auto origins = read ? uint4{} : arena.fold_origins[at];
        const auto source = Reverse ? y
                                    : (box.writer * args.terms + term(at, g)) * args.tokens
                                          + window * Layout::kWindow;
        const unsigned shift = ops::last_set(arena.route.read) - ops::last_set(arena.route.band);
        produce<rows, gradient>(current, identity, y, read, {geometry, at, origins, g},
                                {assignment, at, box.tile_bits, source, y, shift, arena.bands},
                                width);
        at = next;
        g = next_g;
      }
    }
    writer.close();
  }
};

}  // namespace fsla::carry::blackwell
