// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One persistent four-warp worker per instruction stream.
#pragma once

#include "carry/blackwell/fold_worker.cuh"
#include "carry/blackwell/schedule.cuh"
#include "carry/blackwell/image.cuh"
#include "carry/blackwell/read_worker.cuh"

namespace fsla::carry::blackwell {

struct Snapshot {
  unsigned record;

  __device__ unsigned field(unsigned run, unsigned column) const {
    return ops::lane_broadcast(record, InstructionBatch::index(run, column));
  }

  ops::SmemAddr payload;

  __device__ unsigned pair(unsigned column, unsigned index, bool live) const {
    return ops::load_shared_u32_if(payload + 4 * TokenPayload::word(column, index), live);
  }
};

template <int Levels, unsigned Share>
struct Worker {
  using Shape = plan::CarryShapeLayout<Share>;
  using Band = ReadBand<Levels>;
  static constexpr unsigned kBanks = Shape::kBanks, kParts = Shape::kParts;
  static constexpr unsigned kRows = Shape::kReadWarp;
  static_assert(FoldTiles::kPartial + Shape::kPartialSlots * (Share + 8) <= FoldTiles::kColumns);
  CarryPrefix& arena;
  WorkerScratch& scratch;
  unsigned team, rank, lane, slice;
  const ScheduleInputs& args;
  bool issuer;
  PageCursor page;
  unsigned folded = 0, read = 0, loaded = 0;

  //: One setup lane per rank. Both tables are immutable after the entry join.
  __device__ static void prepare(CarryPrefix& arena, WorkerScratch& scratch, FoldGeometry geometry,
                                 unsigned team, unsigned rank) {
    const auto& route = arena.route;
    const auto base = ops::smem_addr(&arena);
    auto& stage = arena.stage[team];
    const auto coords = base + FoldTiles::kSelectors + 1024
                        + Layout::kCoordinates * (team * Layout::kStreamWarps + rank);
    const auto raw_done = ops::smem_addr(&stage.digits[rank]);
    const auto ids = FoldPackets::of(geometry, rank);
    const auto input = FoldTiles::input(team);
    scratch.fold[rank] = {
        {base + route.base(team), base + route.landing(team, rank, false), coords, raw_done},
        {arena.tensor + input, ops::smem_addr(&stage.done[0]), rank & (geometry.banks - 1),
         ids.first | (ids.shift << 8)}};
    const auto owner = team & (route.workers - 1);
    const auto partial =
        arena.tensor + FoldTiles::partial_column(shard_index(owner, Shape::kPartialSlots), Share);
    scratch.read[rank] = {{base + route.landing(team, rank, true), coords, raw_done, partial},
                          {arena.tensor + input, ops::smem_addr(&stage.read_done), rank ^ owner,
                           unsigned(ops::last_set(min(route.read, Shape::kSegment)))}};
  }

  //: Panel origins and mass geometry are fixed through the run. Only packet
  //: validity and the mass substep change the issue operands.
  struct FoldIssue {
    unsigned base, dest, value, input, panel, second, mass, selectors, steps, stride;
    unsigned mass_slot;

    __device__ static FoldIssue bind(const plan::CarryRoute& route, unsigned destination,
                                     unsigned tensor, unsigned input, unsigned panel,
                                     unsigned selectors) {
      const unsigned n = route.fragment;
      const auto panel_line = ops::MatrixDescriptor::local_line(panel);
      const auto selector_line = ops::MatrixDescriptor::local_line(selectors);
      const auto mass_rows = n == 16 ? 64u : 128u;
      const auto value = ops::TensorInstruction::bf16_shared(n, 128).value | 4u | (1u << 16);
      return {tensor,
              tensor + n * destination,
              value,
              input,
              panel_line,
              panel_line + 4 * n,
              ops::TensorInstruction::bf16_shared(8, mass_rows).value | (3u << 15),
              selector_line + 16 * (destination / 4),
              max(1u, min(kBanks, n / 32)),
              n < 64 ? 16u : 32u,
              destination % Layout::kSchedulers};
    }
  };

  __device__ bool operands_ready(bool owns_issue, unsigned id, unsigned threads) const {
    ops::before_tensor_handoff();
    if (owns_issue) {
      ops::rendezvous_group(id, threads);
      ops::after_tensor_handoff();
    } else {
      ops::rendezvous_arrive(id, threads);
    }
    return owns_issue;
  }

  //: @region fold_issue
  __device__ void accumulate(const FoldRun& run, const FoldIssue& mma, unsigned first,
                             ops::SmemAddr completion) {
    const auto operand = ops::MatrixDescriptor::mn<0>(mma.panel, 8, 32);
    const unsigned a = run.length(0) > first ? 0u : ~0u;
    const unsigned b = run.length(1) > first ? 0u : ~0u;
    const auto mask = make_uint4(a, b, kBanks == 2 ? a : ~0u, kBanks == 2 ? b : ~0u);
    ops::accumulate_sparse({mma.dest}, {mma.input}, operand, {mma.base + FoldTiles::kState},
                           {mma.value}, mask, issuer & ((a & b) == 0));
    if constexpr (kBanks == 4) {
      const unsigned c = run.length(2) > first ? 0u : ~0u;
      const unsigned d = run.length(3) > first ? 0u : ~0u;
      const auto second = ops::MatrixDescriptor::mn<0>(mma.second, 8, 32);
      ops::accumulate_sparse({mma.dest}, {mma.input}, second, {mma.base + FoldTiles::kState},
                             {mma.value}, make_uint4(~0u, ~0u, c, d), issuer & ((c & d) == 0));
    }
    if (slice == 0) {
#pragma unroll 1
      for (unsigned m = 0; m < mma.steps; ++m) {
        const auto a =
            ops::MatrixDescriptor::mn<0>(mma.panel + 16 * (m % 2) + 512 * (m / 2), 8, mma.stride);
        const auto b =
            ops::MatrixDescriptor::mn<0>(mma.selectors + 16 * MassCell::selector(m), 8, 16);
        ops::tensor_mma_shared({mma.base + FoldTiles::mass_column(mma.mass_slot)}, a, b, {mma.mass},
                               true, issuer);
      }
    }
    ops::commit_tensor(completion, issuer);
  }

  //: @region fold_run
  __device__ void fold(const Snapshot& item, unsigned row, const PhaseRecord& phase) {
    const auto& route = arena.route;
    const auto origin = item.field(0, 0);
    const auto run =
        FoldRun::decode({origin, item.field(0, 1), item.field(0, 2), item.field(0, 3)});
    const unsigned rounds = ops::warp_uniform(run.rounds);
    const unsigned n = route.fragment;
    const unsigned span = route.span();
    const unsigned part = rank / kBanks;
    const unsigned bank = phase.control.z;
    const unsigned length = run.length(bank);
    const bool identity = length == Layout::kWindow;
    const auto owner = FoldPartition::of(route.banks, part, identity);
    const auto offset = owner.paired ? 0 : part * span;
    const bool contributes = ops::lane_all(offset < n);
    const unsigned digits = item.field(0, 4 + (owner.paired ? bank : rank));
    const auto& layout = owner.paired ? arena.paired_fold : arena.layouts[0];
    DigitProjection<Levels, 16> projection{};
    projection.use(layout, phase.address.y, digits);
    DigitTransfer<Levels> transfer{};
    transfer.bind(projection, args.writers.maps, identity);
    unsigned x[Levels];
    static_for<Levels>([&](auto i) { x[i] = ops::taken_here(projection.source[i].panel.x); });
    auto rows = FoldValues::Rows::bind(args.writers, lane, slice * kParts + part, origin, row);
    if (!owner.supplies(lane)) rows.scale = InstructionBatch::kPacket;
    const unsigned coords = phase.address.z;
    const unsigned bar = phase.address.w;
    const auto coord = ops::taken_here(coords + 4 * (rows.scale >> owner.paired));
    const bool writes = ops::taken_here((rows.scale < InstructionBatch::kPacket) & !identity);
    const auto start = [&](const FoldValues& v, FoldPacket pkt, unsigned count) {
      ops::store_shared_u32_if(coord, v.coordinate, writes);
      ops::async_fence();
      ops::warp_sync();
      if (contributes && count && issuer)
        transfer.start(x, count, identity, origin + pkt.first, coords, bar);
      ops::warp_sync();
    };
    const FoldPackets ids{phase.control.w & 255, phase.control.w >> 8};
    const auto initial = ops::taken_here(FoldPacket::consecutive(run.first, lane));
    const auto packet = [&](unsigned turn, unsigned at) {
      const auto count = min(InstructionBatch::kPacket, max(at, length) - at);
      unsigned pair = FoldPacket::advance(initial, turn);
      if (!identity && count) pair = item.pair(ids.packet(turn), lane >> 2, true);
      return FoldPacket{pair, at, count};
    };
    unsigned at = run.first * InstructionBatch::kPacket;
    const auto first = packet(0, at);
    auto current = FoldValues::fetch(rows, first);
    unsigned count = owner.rows(first.count);
    start(current, first, count);

    const auto panel = phase.address.x;
    const auto input = phase.control.x;
    const auto lead = layout.axes[Levels - 1] & 127;
    const auto u = FoldPartition::expand_lane(lane, lead + 1, route.split);
    const auto k = owner.k(u);
    const auto src = ops::taken_here(FoldPacket::owner(k));
    const auto token = ops::taken_here(owner.row(u));
    Expansion<Levels, Share> expansion{};
    expansion.bind(layout, transfer, digits, token, identity);
    expansion.place(route, lead, k, owner.leaf(u, span, route.split), bank,
                    panel + 64 * (offset + n * (bank / 2)));
    auto mma = FoldIssue::bind(route, run.destination, arena.tensor, input, panel,
                               ops::smem_addr(&arena) + FoldTiles::kSelectors);
    const bool owns_issue = ops::lane_all(rank == team);
    const auto ready = ops::taken_here(1 + 2 * team);
    const auto done_base = phase.control.y;
    const auto target = ops::taken_here(input + (rank << 21));
    auto delta = Stages<2>::stage(folded) * route.panel_bytes;
    typename Expansion<Levels, Share>::Captured captured{};
    FoldPacket next{};
    if (rounds > 1) next = packet(1, at + InstructionBatch::kPacket);
#pragma unroll 1
    for (unsigned i = 0; i < rounds; ++i) {
      const auto key = Stages<2>::stage(folded);
      const auto parity = Stages<2>::parity(folded) ^ 1;
      const auto done = done_base + 8 * key;
      const auto free = ops::mbar_test(done, parity);
      //: Consume the current scale before the refill can reuse its
      //: scoreboard. Keep the transpose independent of the pending LDGs.
      const auto product = ops::lane_broadcast(current.product, src);
      auto transposed = current;
      transposed.transpose();
      if (i + 1 < rounds) current = FoldValues::fetch(rows, next);
      if (contributes) {
        if (count) {
          ops::mbar_wait_suspended(bar, loaded);
          loaded ^= 1;
        }
        expansion.capture(captured, token < count);
      }
      if (i + 1 < rounds) {
        count = owner.rows(next.count);
        start(current, next, count);
        if (i + 2 < rounds) next = packet(i + 2, at + 2 * InstructionBatch::kPacket);
      }
      ops::mbar_wait_asked(free, done, parity);
      ops::after_tensor_handoff();
      transposed.publish({target + 8 * key});
      if (contributes) expansion.publish(captured, span, product, delta, span >= 16 || lane < 16);
      ops::async_fence();
      ops::tensor_writes_done();
      if (operands_ready(owns_issue, ready + key, 128)) {
        auto port = mma;
        port.input += 8 * key;
        port.panel += delta / 16;
        port.second += delta / 16;
        accumulate(run, port, at, done);
      }
      delta ^= route.panel_bytes;
      ++folded;
      at += InstructionBatch::kPacket;
    }
  }

  //: A private slot needs no turn barrier. Only the result is shared.
  __device__ ops::SmemAddr result_gate() const {
    if constexpr (Shape::kPartialSlots == Layout::kSchedulers) return 0;
    return arena.route.concurrent() ? 0 : ops::smem_addr(&arena.turns[team].barrier);
  }

  struct ReadGeometry {
    unsigned n, band, steps, map_slots;
    ops::SmemAddr gate;
  };

  //: @region read_run
  __device__ void read_run(const Snapshot& item, unsigned i, unsigned version, bool wait_image,
                           const PhaseRecord& phase,
                           const DigitProjection<Levels, kRows>& projection,
                           ReadGeometry geometry) {
    const auto gate = geometry.gate;
    const auto run = ReadRun::decode(item.field(i, 0));
    const unsigned origin = item.field(i, 1), row = item.field(i, 2);
    const unsigned n = geometry.n, band = geometry.band;
    const unsigned lead_mask = Band::lead_mask(projection);
    const auto tile = run.tile * n;
    const auto band_start = tile >> ops::last_set(band);
    const auto seg_start = tile >> phase.control.w;
    const auto raw = phase.address.x, coords = phase.address.y, bar = phase.address.z,
               partial = phase.address.w;
    const auto quarter = phase.control.z;
    const bool owns_issue = ops::lane_all(quarter == 3);
    const auto step = ops::TensorInstruction::bf16<Share + plan::CarryLayout::kDen>(4 * kRows);
    const unsigned steps = geometry.steps;
    const auto first_desc =
        ops::load_shared_u32_if(ops::smem_addr(&arena.descriptors[seg_start]), owns_issue);
    const unsigned repeats = ops::warp_uniform(run.repeats);
    DigitTransfer<Levels> transfer{};
    const bool implicit = ops::lane_all(run.ref >= InstructionBatch::kPackets);
    auto transfer_layout = projection;
    const unsigned slots = ops::taken_here(geometry.map_slots);
    static_for<Levels>(
        [&](auto j) { transfer_layout.source[j].gather = (slots >> (8 * j)) & 255; });
    transfer.bind(transfer_layout, args.readers, implicit);
    const auto ready = ops::taken_here(1 + 2 * team);
    const unsigned inputs = phase.control.x;
    const auto target = ops::taken_here(inputs + (rank << 21));
    const auto done = phase.control.y;
    const unsigned width = projection.bytes - 16 * (Levels - 1);
    const unsigned tuple_shift = ops::last_set(width) - 2;
    static_assert(Layout::kReadBatch == 2);
    const bool paired = steps == 2;
    const bool split = width == 16 && paired;
    const auto part_mask = width - 1;
    const auto band_mask = ops::taken_here(band - 1);
#pragma unroll 1
    for (unsigned rep = 0; rep < repeats; ++rep) {
      constexpr unsigned packets = kRows / InstructionBatch::kPacket;
      const auto ref = run.ref + rep * 4 * packets;
      //: Identity runs contain only full stripes. An explicit list can
      //: have an empty final quarter but still shares the issue protocol.
      ReadRows rows;
      if (implicit) {
        rows = ReadRows::of(ref, 4 * kRows, quarter, lane, 0);
      } else {
        const auto length = rep + 1 == repeats ? run.last : 4 * kRows;
        const auto col = ref + quarter * packets + lane / InstructionBatch::kPacket;
        const auto packed = item.pair(col, (lane / 2) & 7, quarter * kRows + lane < length);
        rows = ReadRows::of(ref, length, quarter, lane, packed);
      }
      rows.count = ops::taken_here(rows.count);
      const bool live = lane < rows.count;
      const bool active = ops::lane_any(live);
      const unsigned scale = ops::load_global_u32_if(
          reinterpret_cast<const unsigned*>(args.reader_products) + origin + (live ? rows.id : 0),
          live, 0);
      ops::store_shared_u32_if(coords + 4 * lane, PacketRows::coordinate(origin, rows.id, live),
                               active & !implicit);
      auto descriptor = first_desc;
      auto send = [&](uint4 at) {
        ops::async_fence();
        ops::warp_sync();
        if (issuer) {
          const unsigned fields[4] = {at.x, at.y, at.z, at.w};
          unsigned x[Levels];
          static_for<Levels>([&](auto j) { x[j] = fields[j]; });
          transfer.start(x, rows.count, implicit, origin + rows.first, coords, bar);
        }
        ops::warp_sync();
      };
      auto cursor = ops::smem_addr(arena.bands + band_start);
      uint4 entry{};
      if (active) {
        entry = ops::load_shared_v4(cursor);
        send({item.field(i, 4), item.field(i, 5), item.field(i, 6), item.field(i, 7)});
      }
      DigitPrefix<Levels> prefix{};
      prefix.bind(projection.source);
      if constexpr (Levels > 2) prefix.mask[Levels - 3] = ops::taken_here(prefix.mask[Levels - 3]);
      Band data{};
      data.bind(projection, rows, lane);
      typename Band::LeadingVector first{};
      unsigned retained = 0;
      unsigned k = 0;
#pragma unroll 1
      do {
        const bool incoming = ReadLanding::starts(entry.x);
        if (active) {
          if (incoming) {
            ops::mbar_wait_suspended(bar, loaded);
            loaded ^= 1;
            data.capture_leading();
          }
          data.capture_outside(entry);
          if (k + band < n) {
            cursor += sizeof(uint4);
            entry = ops::load_shared_v4(cursor);
            if (ReadLanding::starts(entry.x)) {
              const auto x = entry.x;
              send({x & 240u, (x >> 8) & 240u, (x >> 16) & 240u, (x >> 24) & 240u});
            }
          }
        }
        if (active && incoming) first = Band::LeadingVector::of(data.vectors[0]);
        const unsigned end = k + band;
#pragma unroll 1
        do {
          const auto offset = k & band_mask;
          const unsigned previous = read ^ 1;
          const auto free = ops::mbar_test(done, previous);
          auto acquire = [&] {
            ops::mbar_wait_asked(free, done, previous);
            ops::after_tensor_handoff();
          };
          if (active) {
            //: A split pair always starts at a tuple boundary. A wider
            //: leading vector supplies both fragments from one factor.
            ops::TensorWords8 lo, hi;
            if (split) {
              const auto f = data.products(offset >> 2, args.byte_unit, k, true, prefix);
              lo = first.scale(ops::pack_bf16x2(f.low, f.low));
              hi = first.scale(ops::pack_bf16x2(f.high, f.high));
            } else {
              if (!(k & lead_mask)) {
                const auto f =
                    data.products(offset >> tuple_shift, args.byte_unit, k, false, prefix);
                retained = ops::pack_bf16x2(f.low, f.low);
              }
              const auto inner = k & part_mask;
              lo = inner ? Band::LeadingVector::of(data.vectors[2]).scale(retained)
                         : first.scale(retained);
              if (paired)
                hi = Band::LeadingVector::of(inner ? data.vectors[3] : data.vectors[1])
                         .scale(retained);
            }
            if (paired) {
              ops::TensorWords16 pair;
              static_for<8>([&](auto j) {
                pair.values[j] = lo.values[j];
                pair.values[j + 8] = hi.values[j];
              });
              acquire();
              ops::write_tensor_words({target}, pair);
            } else {
              acquire();
              ops::write_tensor_words({target}, lo);
            }
            ops::tensor_writes_done();
          } else {
            acquire();
            if (!k) {
              ops::write_tensor_words({target}, ops::TensorWords16{});
              ops::tensor_writes_done();
            }
          }
          if (wait_image) {
            arena.publication.acquire(version);
            wait_image = false;
          }
          if (operands_ready(owns_issue, ready, 128)) {
            if constexpr (Shape::kPartialSlots < Layout::kSchedulers) {
              if (!k && gate) StripeTurn::acquire(gate, 1u ^ (team / StripeTurn::kPairs));
            }
            const auto b = ops::MatrixDescriptor::mn<2 * Share>(descriptor, 0, Share);
            ops::tensor_mma<0>({partial}, {inputs}, b, step, {}, k != 0, issuer, 1);
            ops::tensor_mma<1>(
                {partial}, {inputs + 8},
                ops::MatrixDescriptor::mn<2 * Share>(descriptor + 2 * Share, 0, Share), step, {},
                true, issuer, steps);
            ops::commit_tensor(done, issuer);
            descriptor = ReadImage<Share>::advance(descriptor, k + steps * 16, steps * 16);
          }
          read = previous;
          k += steps * 16;
        } while (k < end);
      } while (k < n);
      ops::mbar_wait_suspended(done, ops::taken_here(read) ^ 1);
      ops::after_tensor_handoff();
      if (active) {
        const auto result = partial + (rank << 21);
        ReadDrain::run<kParts>(args, result, raw, slice, lane, rows, row, __uint_as_float(scale),
                               gate);
      } else if constexpr (Shape::kPartialSlots < Layout::kSchedulers) {
        if (gate) {
          ops::before_tensor_handoff();
          StripeTurn::release(gate, lane);
        }
      }
    }
  }

  //: @region instruction_delivery
  template <bool Read>
  __device__ void consume(unsigned version, unsigned row = 0) {
    bool wait_image = Read;
    //: Only the control word lives in a lane. Explicit ID reads use
    //: the page directly until every rank has returned its credit.
    const auto& record = Read ? scratch.read[rank] : scratch.fold[rank];
    const PhaseRecord phase{ops::load_shared_v4(ops::smem_addr(&record.address)),
                            ops::load_shared_v4(ops::smem_addr(&record.control))};
    DigitProjection<Levels, kRows> projection{};
    ReadGeometry geometry{};
    if constexpr (Read) {
      projection.use(arena.layouts[1], phase.address.x, 0);
      //: One byte per projected map keeps the entire rank's selection
      //: in a single word across the page and reduction loops.
      unsigned maps = 0;
      static_for<Levels>([&](auto j) { maps |= projection.source[j].gather << (8 * j); });
      const auto band = ops::taken_here(arena.route.band);
      geometry = {ops::taken_here(arena.route.read), band,
                  unsigned(ops::warp_uniform(min(band / 16, Layout::kReadBatch))), maps,
                  ops::taken_here(result_gate())};
    }
    const auto record_offset = ops::taken_here(4 * lane);
    const auto record_index = ops::taken_here((lane % 16) >> 2);
#pragma unroll 1
    for (;;) {
      page.acquire();
      const unsigned count = ops::warp_uniform(ops::load_shared_u32(page.base));
      if (count) {
        const Snapshot item{
            ops::load_shared_u32_if(page.base + offsetof(InstructionBatch, work) + record_offset,
                                    record_index < count),
            page.payload()};
        if constexpr (Read) {
#pragma unroll 1
          for (unsigned i = 0; i < count; ++i) {
            read_run(item, i, version, wait_image, phase, projection, geometry);
            wait_image = false;
          }
        } else
          fold(item, row, phase);
      }
      page.release(issuer);
      if (!count) break;
    }
    if constexpr (Read) {
      if (wait_image) arena.publication.acquire(version);
      if constexpr (Shape::kPartialSlots < Layout::kSchedulers) {
        if (!arena.route.concurrent()) {
          join_team();
          if (!rank) arena.turns[team].finish(team / StripeTurn::kPairs, lane);
        }
      }
    } else {
      const auto last = folded - 1;
      ops::mbar_wait_suspended(phase.control.y + 8 * Stages<2>::stage(last),
                               Stages<2>::parity(last));
      ops::after_tensor_handoff();
    }
  }

  //: Pair the two publishers of each fold owner's state. These joins
  //: protect the source independently of remote delivery and image reuse.
  __device__ void join_publishers() const {
    ops::before_tensor_handoff();
    ops::rendezvous_group(13 + team % 2, 256);
    ops::after_tensor_handoff();
  }

  __device__ void join_team() const {
    ops::before_tensor_handoff();
    ops::rendezvous_group(9 + team, 128);
    ops::after_tensor_handoff();
  }

  //: @region state_handoff
  __device__ void run(unsigned windows, unsigned fresh) {
    const auto& route = arena.route;
    const auto workers = ops::warp_uniform(route.workers);
    const bool concurrent = workers < Layout::kSchedulers;
    const auto reader_first = Layout::kSchedulers - workers;
    const StateOwner<Share> owner{team, rank, lane, slice};
#pragma unroll 1
    for (unsigned w = 0; w < windows; ++w) {
      const bool prior = w >= fresh;
      const unsigned version = (w - fresh) & 1;
      if (prior) {
        arena.publication.reserve(version);
        if (concurrent) join_publishers();
        ops::after_tensor_handoff();
        owner.publish(arena, route);
        arena.publication.image.ready.publish(lane);
        if (concurrent)
          join_publishers();
        else
          join_team();
      }
      if (team < workers) {
        if (!slice) {
          const unsigned used = 32 * route.banks * route.fragment;
          const unsigned padding = ops::warp_uniform(route.panel_bytes - used);
          if (padding) {
            const auto base = ops::smem_addr(&arena) + route.base(team) + used;
            const unsigned local = 16 * (rank * 32 + lane);
#pragma unroll 1
            for (unsigned j = 0; j < padding; j += 16 * 128) {
              ops::store_shared_u128_if(base + j + local, {}, j + local < padding);
              ops::store_shared_u128_if(base + route.panel_bytes + j + local, {},
                                        j + local < padding);
            }
            ops::async_fence();
            //: An empty fold skips the operand handoff. Retire all padding
            //: stores before another rank can land read digits over them.
            if (!concurrent) join_team();
          }
        }
        consume<false>(0, arena.value_origin + w * Layout::kWindow * args.writers.heads);
      }
      if (prior && team >= reader_first) {
        if constexpr (kParts == 1) owner.save_mass(arena, route);
        consume<true>(version);
        if (w + 1 < windows)
          arena.publication.release(version, (team - reader_first) * Layout::kStreamWarps + rank,
                                    lane, Shape::kImageBytes);
        if constexpr (kParts == 1) owner.restore_mass(arena, route);
        ops::async_fence();
        join_team();
      }
    }
  }
};
}  // namespace fsla::carry::blackwell
