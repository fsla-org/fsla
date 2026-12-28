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
    FoldValues pending{};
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
      if (i + 1 < rounds) pending = FoldValues::fetch(rows, next);
      if (contributes) {
        if (count) {
          ops::mbar_wait_suspended(bar, loaded);
          loaded ^= 1;
        }
        expansion.capture(captured, token < count);
      }
      if (i + 1 < rounds) {
        count = owner.rows(next.count);
        start(pending, next, count);
        if (i + 2 < rounds) next = packet(i + 2, at + 2 * InstructionBatch::kPacket);
      }
      current.transpose();
      ops::mbar_wait_asked(free, done, parity);
      ops::after_tensor_handoff();
      current.publish({target + 8 * key});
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
      if (i + 1 < rounds) current = pending;
    }
  }

  //: A private slot needs no turn barrier. Only the result is shared.
  __device__ ops::SmemAddr result_gate() const {
    if constexpr (Shape::kPartialSlots == Layout::kSchedulers) return 0;
    return arena.route.concurrent() ? 0 : ops::smem_addr(&arena.turns[team].barrier);
  }

  //: @region read_run
  __device__ void read_run(const Snapshot& item, unsigned i, unsigned version, bool wait_image,
                           const PhaseRecord& phase,
                           const DigitProjection<Levels, kRows>& projection) {
    const auto gate = ops::taken_here(result_gate());
    const auto previous_turn = ops::taken_here(1u ^ (team / StripeTurn::kPairs));
    const auto run = ReadRun::decode(item.field(i, 0));
    const unsigned origin = item.field(i, 1), row = item.field(i, 2);
    const unsigned n = arena.route.read, band = arena.route.band;
    const auto segment = 1u << phase.control.w;
    const auto tile = run.tile * n;
    const auto band_start = tile >> ops::last_set(band);
    const auto seg_start = tile >> phase.control.w;
    const auto raw = phase.address.x, coords = phase.address.y, bar = phase.address.z,
               partial = phase.address.w;
    const auto quarter = phase.control.z;
    const bool owns_issue = ops::lane_all(quarter == 3);
    const auto step = ops::TensorInstruction::bf16<Share + plan::CarryLayout::kDen>(4 * kRows);
    const unsigned steps = ops::warp_uniform(min(band / 16, Layout::kReadBatch));
    const auto first_desc =
        ops::load_shared_u32_if(ops::smem_addr(&arena.descriptors[seg_start]), owns_issue);
    using Stage = Stages<1>;
    const unsigned repeats = ops::warp_uniform(run.repeats);
    DigitTransfer<Levels> transfer{};
    const bool implicit = run.ref >= InstructionBatch::kPackets;
    transfer.bind(projection, args.readers, implicit);
    const auto ready = ops::taken_here(1 + 2 * team);
#pragma unroll 1
    for (unsigned rep = 0; rep < repeats; ++rep) {
      constexpr unsigned packets = kRows / InstructionBatch::kPacket;
      const auto ref = run.ref + rep * 4 * packets;
      const auto length = rep + 1 == repeats ? run.last : 4 * kRows;
      const auto col = ref + quarter * packets + lane / InstructionBatch::kPacket;
      const bool live = quarter * kRows + lane < length;
      const auto packed = item.pair(col, (lane / 2) & 7, live && !implicit);
      const auto rows = ReadRows::of(ref, length, quarter, lane, packed);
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
      uint4 entry{};
      if (active) {
        entry = arena.bands[band_start];
        send({item.field(i, 4), item.field(i, 5), item.field(i, 6), item.field(i, 7)});
      }
      DigitPrefix<Levels> prefix{};
      prefix.bind(projection.source);
      Band data{};
      data.bind(projection, rows, lane);
      unsigned retained = 0;
#pragma unroll 1
      for (unsigned at = 0; at < n; at += band) {
        const bool repeat = Levels > 1 && (entry.x & ReadLanding::kRepeat);
        if (active) {
          if (ReadLanding::starts(entry.x)) {
            ops::mbar_wait_suspended(bar, loaded);
            loaded ^= 1;
          }
          data.capture(entry);
          if (at + band < n) {
            entry = arena.bands[band_start + ((at + band) >> ops::last_set(band))];
            if (ReadLanding::starts(entry.x)) {
              const auto x = entry.x;
              send({x & 240u, (x >> 8) & 240u, (x >> 16) & 240u, (x >> 24) & 240u});
            }
          }
        }
        const auto width = active ? data.width : band;
        typename Band::LeadingVector first{};
        if (active) first = Band::LeadingVector::of(data.vectors[0]);
#pragma unroll 1
        for (unsigned outer = 0; outer < band; outer += max(32u, width)) {
          const auto tuple = outer >> ops::last_set(width);
          unsigned factor = retained;
          if (active && !repeat) {
            factor = data.factor(tuple, args.byte_unit, at + outer, prefix);
            retained = factor;
          }
#pragma unroll 1
          for (unsigned inner = 0; inner < width; inner += 32) {
            const unsigned k = at + outer + inner;
            const unsigned key = Stage::stage(read);
            const ops::SmemAddr done = phase.control.y + 8 * key;
            const unsigned inputs = phase.control.x;
            const unsigned target = inputs + (rank << 21);
            const unsigned previous = Stage::parity(read) ^ 1;
            const auto free = ops::mbar_ask(done, previous);
            ops::TensorWords8 operand{};
            if (active) {
              if (inner)
                operand = Band::LeadingVector::of(data.vectors[2]).scale(factor);
              else
                operand = first.scale(factor);
            }
            ops::mbar_wait_asked(free, done, previous);
            ops::after_tensor_handoff();
            if (!k || active) {
              ops::write_tensor_words({target}, operand);
              if (steps == 2) {
                if (active)
                  operand = width == 16
                                ? first.scale(data.factor(tuple + 1, args.byte_unit,
                                                          at + outer + 16, prefix))
                                : Band::LeadingVector::of(inner ? data.vectors[3] : data.vectors[1])
                                      .scale(factor);
                ops::write_tensor_words({target + 8}, operand);
              }
              ops::tensor_writes_done();
            }
            if (wait_image && !k) arena.publication.acquire(version);
            if (operands_ready(owns_issue, ready + key, 128)) {
              if constexpr (Shape::kPartialSlots < Layout::kSchedulers) {
                if (!k && gate) StripeTurn::acquire(gate, previous_turn);
              }
              if (k && !(k & (segment - 1)))
                descriptor = arena.descriptors[seg_start + (k >> ops::last_set(segment))];
              const auto b = ops::MatrixDescriptor::mn<2 * Share>(descriptor, 0, Share);
              ops::tensor_mma<0>({partial}, {inputs}, b, step, {}, k != 0, issuer, 1);
              ops::tensor_mma<1>(
                  {partial}, {inputs + 8},
                  ops::MatrixDescriptor::mn<2 * Share>(descriptor + 2 * Share, 0, Share), step, {},
                  true, issuer, steps);
              ops::commit_tensor(done, issuer);
              descriptor += 4 * Share;
            }
            ++read;
          }
        }
      }
      wait_image = false;
      const unsigned last = read - 1;
      ops::mbar_wait_suspended(phase.control.y + 8 * Stage::stage(last), Stage::parity(last));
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
    if constexpr (Read) projection.use(arena.layouts[1], phase.address.x, 0);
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
            read_run(item, i, version, wait_image, phase, projection);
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
