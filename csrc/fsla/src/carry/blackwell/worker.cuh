// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One physical worker alternates two independently credited instruction streams.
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

  unsigned words[8];

  __device__ unsigned pair(unsigned index, unsigned lane) const {
    unsigned word = index < 4 ? words[0] : words[1];
    if (index >= 8) {
      word = words[2];
      static_for<5>([&](auto i) {
        if (index / 4 == i + 3) word = words[i + 3];
      });
    }
    return ops::lane_broadcast(word, 8 * (index & 3) + (lane >> 2));
  }
};

template <int Levels, unsigned Share>
struct Worker {
  using Shape = plan::CarryShapeLayout<Share>;
  using Image = ReadImage<Share>;
  using Band = ReadBand<Levels>;
  static constexpr unsigned kBanks = Shape::kBanks, kParts = Shape::kParts;
  static constexpr unsigned kRows = Shape::kReadWarp;
  static_assert(FoldTiles::kPartial + Layout::kTeams * (Share + 8)
                <= FoldTiles::mass_column(Layout::kSchedulers - 1));
  CarryPrefix& arena;
  unsigned team, rank, lane, slice;
  const ScheduleInputs& args;
  bool issuer;

  //: Page and TMA parity belong to one stream and rank. Operand visit
  //: counts belong to the physical worker, shared across its two streams.
  unsigned pages[Layout::kContexts]{}, loaded[Layout::kContexts]{};
  unsigned folded = 0, read = 0;

  __device__ unsigned stream(unsigned side) const { return team + Layout::kTeams * side; }

  struct FoldPhase {
    FoldValues::Rows values;
    plan::CarryRoute route;
    FoldPackets packets;
    unsigned tensor;
    ops::SmemAddr panel, landing;
    unsigned row_lane;
  };

  __device__ unsigned coords(unsigned side) const {
    return ops::smem_addr(&arena) + FoldTiles::kSelectors + 1024
           + Layout::kCoordinates * (stream(side) * Layout::kStreamWarps + rank);
  }

  __device__ unsigned barrier(unsigned side) const {
    return ops::smem_addr(&arena.stage[team].digits[side][rank]);
  }

  //: @region instruction_delivery
  template <bool Read>
  __device__ unsigned take(unsigned side, Snapshot& item, FoldPackets packets = {}) {
    auto& page = arena.ring.stream.slots[stream(side)][0];
    page.credit.ready.acquire(pages[side]);
    const auto& batch = page.storage;
    const auto h = ops::load_shared_v4(ops::smem_addr(&batch.control.header));
    const BatchHeader header{static_cast<unsigned>(ops::warp_uniform(h.x)), h.y};
    item.record = ops::load_shared_u32_if(ops::smem_addr(&batch.control.work[0]) + 4 * lane,
                                          ((lane % 16) >> 2) < header.count);
    if (ops::lane_any(header.packets != 0)) {
      const auto word = [&](unsigned column) {
        return ops::load_shared_u32_if(
            ops::smem_addr(&batch.data) + 4 * TokenPayload::word(column, lane & 7),
            header.live(column));
      };
      if constexpr (Read) {
        const unsigned quarter = rank ^ stream(side);
        static_for<2>([&](auto j) {
          const unsigned k = 4 * j + lane / 8;
          item.words[j] = word((k / 2) * 8 + 2 * quarter + (k % 2));
        });
      } else {
        const unsigned first = packets.packet(lane / 8);
        //: Use the final occupied column to bound every rank's snapshot.
        const unsigned last = packets.last_word(ops::last_set(header.packets));
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
          if (j > last) break;
          item.words[j] = word(first + ((4 * j) << packets.shift));
        }
      }
    }
    page.release(lane, 1);
    pages[side] ^= 1;
    return header.count;
  }

  struct FoldIssue {
    unsigned base, dest, value, input, panel, second, mass, selectors, steps, stride;

    __device__ static FoldIssue bind(const plan::CarryRoute& route, unsigned destination,
                                     unsigned tensor, unsigned input, unsigned panel,
                                     unsigned selectors) {
      const unsigned n = route.fragment;
      const auto panel_line = ops::MatrixDescriptor::local_line(panel);
      const auto selector_line = ops::MatrixDescriptor::local_line(selectors);
      return {tensor,
              tensor + n * destination,
              ops::TensorInstruction::bf16_shared(n, 128).value | 4u | (1u << 16),
              input,
              panel_line,
              panel_line + 4 * n,
              ops::TensorInstruction::bf16_shared(8, n == 16 ? 64 : 128).value | (3u << 15),
              selector_line + 16 * (destination / Layout::kSchedulers),
              max(1u, min(kBanks, n / 32)),
              n < 64 ? 16u : 32u};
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
        ops::tensor_mma_shared(
            {mma.base + FoldTiles::mass_column(run.destination % Layout::kSchedulers)}, a, b,
            {mma.mass}, true, issuer);
      }
    }
    ops::commit_tensor(completion, issuer);
  }

  //: Coordinate and barrier addresses belong to the executing stream.
  //: Rebind at execution instead of carrying them through the other run.
  struct FoldPort {
    unsigned coords, slot, done;
    bool writes;
  };

  struct FoldHead {
    Snapshot snapshot;
    FoldRun run;
    unsigned origin, scale;
    FoldValues first;
    DigitTransfer<Levels> transfer;
    unsigned x[Levels];
    unsigned length, digits;

    __device__ FoldPacket packet(unsigned turn, unsigned at, unsigned lane,
                                 unsigned initial) const {
      const unsigned count = min(InstructionBatch::kPacket, max(at, length) - at);
      unsigned pair = FoldPacket::advance(initial, turn);
      if (!identity() && count) pair = snapshot.pair(turn, lane);
      return {pair, at, count};
    }

    __device__ bool identity() const { return length == Layout::kWindow; }
  };

  __device__ auto partition(bool identity) const {
    return FoldPartition::of(kBanks, rank / kBanks, identity);
  }

  __device__ const DigitLayout& fold_layout(const FoldPartition& owner) const {
    return owner.paired ? arena.paired_fold : arena.layouts[0];
  }

  __device__ FoldPort bind_port(unsigned side, const FoldPartition& owner,
                                const FoldHead& work) const {
    const auto coord = coords(side);
    //: A scale supplier also provides the coordinate, even for a
    //: channel tail. Paired ranks each store only their own parity.
    const auto scale = work.scale;
    const auto index = scale >> owner.paired;
    return {ops::taken_here(coord), ops::taken_here(coord + 4 * index),
            ops::taken_here(barrier(side)),
            bool(ops::taken_here((scale < InstructionBatch::kPacket) & !work.identity()))};
  }

  __device__ void start_fold(const FoldPort& port, const FoldHead& work, const FoldValues& values,
                             FoldPacket packet, unsigned count) const {
    ops::store_shared_u32_if(port.slot, values.coordinate, port.writes);
    ops::async_fence();
    ops::warp_sync();
    if (count && issuer)
      work.transfer.start(work.x, count, work.identity(), work.origin + packet.first, port.coords,
                          port.done);
    ops::warp_sync();
  }

  //: A lookahead context occupies its private raw landing and one value bank.
  //: Tensor and shared coefficient stages are acquired only by the executing context.
  __device__ bool prime_fold(unsigned side, const FoldPhase& phase, FoldHead& work) {
    if (!take<false>(side, work.snapshot, phase.packets)) return false;
    const auto& source = phase.values;
    const auto& item = work.snapshot;
    const unsigned origin = item.field(0, 0);
    work.run = FoldRun::decode({origin, item.field(0, 1), item.field(0, 2), item.field(0, 3)});
    work.length = work.run.length(rank % kBanks);
    const auto owner = partition(work.identity());
    work.digits = item.field(0, 4 + (owner.paired ? rank % kBanks : rank));
    work.origin = origin;
    work.scale = owner.supplies(lane) ? source.scale : InstructionBatch::kPacket;
    const auto packet = work.packet(0, work.run.first * InstructionBatch::kPacket, lane,
                                    FoldPacket::consecutive(work.run.first, lane));
    work.first = FoldValues::fetch(source, packet, work.origin, work.scale);
    DigitProjection<Levels, 16> data{};
    data.use(fold_layout(owner), phase.landing + side * phase.route.fold_pitch, work.digits);
    work.transfer.bind(data, args.writers.maps, work.identity());
    static_for<Levels>([&](auto i) { work.x[i] = ops::taken_here(data.source[i].panel.x); });
    start_fold(bind_port(side, owner, work), work, work.first, packet, owner.rows(packet.count));
    return true;
  }

  //: @region fold_run
  __device__ void fold(unsigned side, const FoldPhase& phase, const FoldHead& work) {
    const auto& run = work.run;
    const auto& route = phase.route;
    const auto& source = phase.values;
    const auto rounds = ops::warp_uniform(run.rounds);
    const unsigned bank = rank % kBanks;
    const unsigned span = route.span();
    const auto geometry = partition(work.identity());
    const FoldPartition owner{ops::taken_here(geometry.paired), ops::taken_here(geometry.side)};
    const auto raw_port = bind_port(side, owner, work);
    const auto packet_lane = ops::taken_here(lane);
    const auto first_pair = ops::taken_here(FoldPacket::consecutive(run.first, lane));
    const unsigned offset = owner.paired ? 0 : (rank / kBanks) * span;
    const auto input = phase.tensor + FoldTiles::fold_input(team, Stages<2>::stage(folded));
    const auto panel_bytes = route.panel_bytes;
    const auto& layout = fold_layout(owner);
    const unsigned lead_mask = layout.axes[Levels - 1] & 127;
    const auto row_lane = phase.row_lane;
    const bool contributes = span >= 16 || lane < 16;
    const auto k = owner.k(row_lane);
    Expansion<Levels, Share> expansion{};
    expansion.bind(layout, work.transfer, work.digits, owner.row(row_lane), work.identity());
    expansion.place(route, lead_mask, k, owner.leaf(row_lane, span, route.split), bank,
                    phase.panel + 64 * (offset + route.fragment * (bank / 2)));
    auto mma = FoldIssue::bind(route, run.destination, phase.tensor, input, phase.panel,
                               ops::smem_addr(&arena) + FoldTiles::kSelectors);
    const bool owns_issue = ops::lane_all(rank == team);
    auto target = ops::taken_here(input + (rank << 21));
    unsigned delta = Stages<2>::stage(folded) * panel_bytes;
    const auto done_base = ops::taken_here(ops::smem_addr(&arena.stage[team].done[0]));
    const auto ready_base = ops::taken_here(1 + 2 * team);
    const auto scale_lane = ops::taken_here(FoldPacket::owner(k));
    const auto row = ops::taken_here(contributes ? owner.row(row_lane) : InstructionBatch::kPacket);
    //: Only completed transfers advance this side's epoch.
    auto& parity_raw = loaded[side];
    auto current = work.first;
    //: Give both turns a defined inactive path. Otherwise partially written
    //: vectors can occupy registers across the other turn and even readout.
    typename Expansion<Levels, Share>::Captured digits{};
    FoldPacket packet{};
    FoldValues pending{};
    //: The snapshot index is local to the run. The packet's first
    //: token ordinal also includes earlier pages of this list.
    unsigned at = run.first * InstructionBatch::kPacket;
    unsigned count = owner.rows(min(InstructionBatch::kPacket, max(at, work.length) - at));
#pragma unroll 1
    for (unsigned i = 0; i < rounds; ++i) {
      const unsigned key = Stages<2>::stage(folded);
      const unsigned parity = Stages<2>::parity(folded);
      const auto done = done_base + 8 * key;
      const auto free = ops::mbar_test(done, parity ^ 1);
      if (i + 1 < rounds) {
        packet = work.packet(i + 1, at + InstructionBatch::kPacket, packet_lane, first_pair);
        pending = FoldValues::fetch(source, packet, work.origin, work.scale);
      }
      if (count) {
        ops::mbar_wait_suspended(raw_port.done, parity_raw);
        parity_raw ^= 1;
      }
      expansion.capture(digits, row < count);
      if (i + 1 < rounds) {
        count = ops::taken_here(owner.rows(packet.count));
        start_fold(raw_port, work, pending, packet, count);
      }
      current.transpose();
      const auto product = ops::lane_broadcast(current.product, scale_lane);
      ops::mbar_wait_asked(free, done, parity ^ 1);
      ops::after_tensor_handoff();
      current.publish({target});
      expansion.publish(digits, span, product, delta, contributes);
      ops::async_fence();
      ops::tensor_writes_done();
      if (operands_ready(owns_issue, ready_base + key, 128)) {
        auto port = mma;
        port.panel += delta / 16;
        port.second += delta / 16;
        accumulate(run, port, at, done);
      }
      constexpr unsigned toggle = FoldTiles::fold_input(0, 0) ^ FoldTiles::fold_input(0, 1);
      static_assert(FoldTiles::kPort == 32 && toggle == 24);
      target ^= toggle;
      mma.input ^= toggle;
      delta ^= panel_bytes;
      ++folded;
      at += InstructionBatch::kPacket;
      if (i + 1 < rounds) current = pending;
    }
  }

  //: Two private cursor snapshots survive between visits to a stream. One
  //: record may cover several full stripes before its final partial stripe.
  struct ReadCursor {
    Snapshot item;
    unsigned count, index, repeat;
    ReadRun run;
    uint4 aligned;
    unsigned origin, row;
  };

  struct ReadHead {
    ReadRows rows;
    unsigned tile, origin, row, scale;
    bool active;
    uint4 entry;
  };

  using ReadProjection = DigitProjection<Levels, kRows>;

  __device__ ReadProjection read_projection(unsigned side) const {
    ReadProjection data{};
    data.use(arena.layouts[1],
             ops::smem_addr(&arena) + arena.route.landing(stream(side), rank, true), 0);
    return data;
  }

  struct ReadPhase {
    unsigned leaves, band, segment, steps, tensor;
    ReadProjection digits[Layout::kContexts];
    DigitTransfer<Levels> transfer[Layout::kContexts];
  };

  __device__ ReadPhase read_phase() const {
    const auto n = arena.route.read;
    const auto band = arena.route.band;
    ReadPhase phase{n,
                    band,
                    static_cast<unsigned>(ops::warp_uniform(min(n, Shape::kSegment))),
                    static_cast<unsigned>(ops::warp_uniform(min(band / 16, Layout::kReadBatch))),
                    arena.tensor,
                    {},
                    {}};
    static_for<Layout::kContexts>([&](auto i) {
      phase.digits[i] = read_projection(i);
      phase.transfer[i].bind(phase.digits[i], args.readers, false);
    });
    return phase;
  }

  __device__ void start_read(unsigned side, const DigitTransfer<Levels>& projection,
                             const ReadHead& head, uint4 aligned) const {
    ops::async_fence();
    ops::warp_sync();
    if (issuer) {
      const unsigned fields[4] = {aligned.x, aligned.y, aligned.z, aligned.w};
      unsigned x[Levels];
      static_for<Levels>([&](auto i) { x[i] = fields[i]; });
      //: The physical plane and row width stay fixed. Rectangle maps
      //: follow the gather maps for that plane in DigitMaps::slot.
      auto transfer = projection;
      static_for<Levels>(
          [&](auto i) { transfer.handle[i] += head.rows.implicit * DigitMaps::kWidths; });
      transfer.start(x, head.rows.count, head.rows.implicit, head.origin + head.rows.first,
                     coords(side), barrier(side));
    }
  }

  __device__ bool prime_read(unsigned side, const ReadPhase& phase, ReadCursor& cursor,
                             ReadHead& head) {
    if (!cursor.repeat) {
      auto& item = cursor.item;
      if (cursor.index == cursor.count) {
        cursor.index = 0;
        cursor.count = take<true>(side, item);
        if (!cursor.count) return false;
      }
      const auto i = cursor.index++;
      cursor.run = ReadRun::decode(item.field(i, 0));
      cursor.origin = item.field(i, 1);
      cursor.row = item.field(i, 2);
      cursor.aligned = {item.field(i, 4), item.field(i, 5), item.field(i, 6), item.field(i, 7)};
    }
    const auto& run = cursor.run;
    const unsigned ref = run.ref + cursor.repeat * ReadStripe<Layout::kReadRows>::kPackets;
    const auto packed = ops::lane_broadcast(
        (ref & 16) ? cursor.item.words[1] : cursor.item.words[0], 2 * (ref & 15) + lane / 2);
    const bool last = ++cursor.repeat == run.repeats;
    if (last) cursor.repeat = 0;
    head.rows =
        ReadRows::of(ref, last ? run.last : Layout::kReadRows, rank ^ stream(side), lane, packed);
    head.origin = cursor.origin;
    head.row = cursor.row;
    head.tile = run.tile * phase.leaves;
    const bool live = lane < head.rows.count;
    head.active = ops::lane_any(live);
    head.scale = ops::load_global_u32_if(reinterpret_cast<const unsigned*>(args.reader_products)
                                             + cursor.origin + (live ? head.rows.id : 0),
                                         live, 0);
    if (head.active) {
      const auto coordinate = PacketRows::coordinate(cursor.origin, head.rows.id, live);
      ops::store_shared_u32_if(coords(side) + 4 * lane, coordinate, !head.rows.implicit);
      head.entry = arena.bands[head.tile >> ops::last_set(phase.band)];
      start_read(side, phase.transfer[side], head, cursor.aligned);
    }
    return true;
  }

  //: @region read_run
  __device__ void read_stripe(unsigned side, const ReadPhase& phase, const ReadHead& head,
                              unsigned version, bool wait_image) {
    const auto n = phase.leaves, band = phase.band;
    const auto segment = phase.segment;
    const auto seg_start = head.tile >> ops::last_set(segment);
    const auto tensor = phase.tensor;
    const auto partial = tensor + FoldTiles::partial_column(team, Share);
    const bool owns_issue = ops::lane_all(rank == team);
    const auto step =
        ops::TensorInstruction::bf16<Share + plan::CarryLayout::kDen>(Layout::kReadRows);
    const auto steps = phase.steps;
    auto descriptor =
        ops::load_shared_u32_if(ops::smem_addr(&arena.descriptors[seg_start]), owns_issue);
    using Stage = Stages<2>;
    const auto input_port = tensor + FoldTiles::read_input(team, 0);
    //: The full 512-column reservation starts at column zero. The two
    //: inputs of this worker differ only in bit four of the column.
    static_assert(FoldTiles::kPort == 32 && !(FoldTiles::kInput & 16));
    unsigned inputs = input_port + 16 * Stage::stage(read);
    unsigned target = inputs + (rank << 21);
    const auto done_base = ops::taken_here(ops::smem_addr(&arena.stage[team].read_done[0]));
    const auto ready_base = ops::taken_here(1 + 2 * team);
    auto entry = head.entry;
    unsigned retained = 0;
    const bool active = head.active;
    auto& parity_raw = loaded[side];
    const auto raw_done = ops::taken_here(barrier(side));
    DigitPrefix<Levels> prefix{};
    const auto& data = phase.digits[side];
    prefix.bind(data.source);
    Band digits{};
    digits.bind(data, head.rows, lane);
#pragma unroll 1
    for (unsigned at = 0; at < n; at += band) {
      typename Band::LeadingVector first{};
      const bool repeat = Levels > 1 && (entry.x & ReadLanding::kRepeat);
      if (active) {
        if (ReadLanding::starts(entry.x)) {
          ops::mbar_wait_suspended(raw_done, parity_raw);
          parity_raw ^= 1;
        }
        digits.capture(entry);
        //: Consume the first vector before loading the next band entry.
        //: This releases its scoreboard slot while the other scale is pending.
        first = Band::LeadingVector::of(digits.vectors[0]);
        if (at + band < n) {
          entry = arena.bands[(head.tile + at + band) >> ops::last_set(band)];
          if (ReadLanding::starts(entry.x)) {
            const auto x = entry.x;
            start_read(side, phase.transfer[side], head,
                       {x & 240u, (x >> 8) & 240u, (x >> 16) & 240u, (x >> 24) & 240u});
          }
        }
      }
      const auto width = active ? digits.width : band;
      const auto paired = width == 16 && steps == 2;

      //: Two factors for a split pair, one for a common leading vector.
      //: The stripe retains its prefix across band changes.
      const auto prepare = [&](unsigned offset) {
        const unsigned tuple = offset >> ops::last_set(width);
        const auto f = digits.factor(tuple, args.byte_unit, at + offset, prefix);
        //: The second K16 is always 16 modulo 32. A power-of-two
        //: parent stride divides that position exactly when it divides 16.
        const auto g = paired ? digits.factor(tuple + 1, args.byte_unit, 16, prefix) : f;
        return make_uint2(f, g);
      };
      auto factors = make_uint2(retained, retained);
      if (active && !repeat) factors = prepare(0);
      retained = factors.x;
#pragma unroll 1
      for (unsigned offset = 0; offset < band; offset += 32) {
        const unsigned k = at + offset;
        const unsigned key = Stage::stage(read);
        const unsigned done = done_base + 8 * key;
        const unsigned previous = Stage::parity(read) ^ 1;
        const auto free = ops::mbar_test(done, previous);
        const auto current = factors;
        const ReadPair pair{offset, width};
        if (active && pair.advance(band)) factors = prepare(offset + 32);
        if (active) {
          const auto low = pair.upper()
                               ? Band::LeadingVector::of(digits.vectors[2]).scale(current.x)
                               : first.scale(current.x);
          if (steps == 2) {
            const auto high = paired ? first.scale(current.y)
                                     : Band::LeadingVector::of(pair.upper() ? digits.vectors[3]
                                                                            : digits.vectors[1])
                                           .scale(current.x);
            ops::mbar_wait_asked(free, done, previous);
            ops::after_tensor_handoff();
            ops::write_tensor_words({target}, low);
            ops::write_tensor_words({target + 8}, high);
          } else {
            ops::mbar_wait_asked(free, done, previous);
            ops::after_tensor_handoff();
            ops::write_tensor_words({target}, low);
          }
          ops::tensor_writes_done();
        } else {
          ops::mbar_wait_asked(free, done, previous);
          ops::after_tensor_handoff();
          if (k < 64) {
            ops::write_tensor_words({target}, ops::TensorWords16{});
            ops::tensor_writes_done();
          }
        }
        if (wait_image && !k) arena.publication.acquire(version);
        if (operands_ready(owns_issue, ready_base + key, 128)) {
          if (k && !(k & (segment - 1)))
            descriptor = arena.descriptors[seg_start + (k >> ops::last_set(segment))];
          const auto b = ops::MatrixDescriptor::mn<2 * Share>(descriptor, 0, Share);
          ops::tensor_mma<0>({partial}, {inputs}, b, step, {}, k != 0, issuer, 1);
          ops::tensor_mma<1>({partial}, {inputs + 8},
                             ops::MatrixDescriptor::mn<2 * Share>(descriptor + 2 * Share, 0, Share),
                             step, {}, true, issuer, steps);
          ops::commit_tensor(done, issuer);
          descriptor += 4 * Share;
        }
        inputs ^= 16;
        target ^= 16;
        ++read;
      }
    }
    const unsigned last = read - 1;
    ops::mbar_wait_suspended(ops::smem_addr(&arena.stage[team].read_done[Stage::stage(last)]),
                             Stage::parity(last));
    ops::after_tensor_handoff();
    if (active) {
      const auto result = partial + (rank << 21);
      ReadDrain::run<kParts>(args, result, data.source[0].raw, slice, lane, head.rows, head.row,
                             __uint_as_float(head.scale));
    }
    //: Rejoin after the conditional drain, including empty quarters.
    ops::warp_sync();
  }

  //: A turn primes one stream before executing the other. A close retires
  //: only that stream for this phase. No future-phase page can enter the pair.
  template <bool Read>
  __device__ void consume(unsigned version, unsigned row = 0) {
    using Head = std::conditional_t<Read, ReadHead, FoldHead>;
    //: Neither the route nor the two landing bases change within the phase.
    //: Keep them out of the alternating instruction heads.
    std::conditional_t<Read, ReadPhase, FoldPhase> phase;
    if constexpr (Read) {
      phase = read_phase();
    } else {
      const auto& route = arena.route;
      const auto base = ops::smem_addr(&arena);
      const auto panel = base + route.base(team);
      const auto landing = base + route.landing(stream(0), rank, false);
      //: The lane permutation uses min(width, split). The split fits
      //: even the narrower of the paired and unpaired projections.
      const auto width = 1 + (arena.layouts[0].axes[Levels - 1] & 127);
      phase = {FoldValues::Rows::bind(args.writers, lane, slice * kParts + rank / kBanks, row),
               route,
               arena.packets[rank],
               arena.tensor,
               ops::taken_here(panel),
               landing,
               ops::taken_here(FoldPartition::expand_lane(lane, width, route.split))};
    }
    //: The two calls in StreamPair::run have constant indices. The head
    //: and page cursor stay with their stream through every repeat.
    static_assert(Layout::kContexts == 2);
    ReadCursor cursors[Layout::kContexts]{};
    Head heads[Layout::kContexts]{};
    bool wait_image = Read;
    StreamPair::run(
        [&](unsigned side) {
          if constexpr (Read)
            return prime_read(side, phase, cursors[side], heads[side]);
          else
            return prime_fold(side, phase, heads[side]);
        },
        [&](unsigned side) {
          if constexpr (Read) {
            read_stripe(side, phase, heads[side], version, wait_image);
            wait_image = false;
          } else {
            fold(side, phase, heads[side]);
          }
        });
    if constexpr (Read) {
      if (wait_image) arena.publication.acquire(version);
    } else {
      const auto last = folded - 1;
      ops::mbar_wait_suspended(ops::smem_addr(&arena.stage[team].done[Stages<2>::stage(last)]),
                               Stages<2>::parity(last));
      ops::after_tensor_handoff();
    }
  }

  //: @region state_handoff
  __device__ void run(unsigned windows, unsigned fresh) {
    const auto& route = arena.route;
#pragma unroll 1
    for (unsigned w = 0; w < windows; ++w) {
      if (w >= fresh) {
        const unsigned version = (w - fresh) & 1;
        arena.publication.reserve(version);
        ops::after_tensor_handoff();
#pragma unroll 1
        for (unsigned i = 0; i < Layout::kContexts; ++i) {
          const StateOwner<Share> owner{stream(i), rank, lane, slice};
          owner.publish(arena, route);
        }
        arena.publication.image.ready.publish(lane);
        consume<true>(version);
        if (w + 1 < windows)
          arena.publication.release(version, team * Layout::kStreamWarps + rank, lane,
                                    Shape::kImageBytes);
        ops::async_fence();
        ops::before_tensor_handoff();
        ops::rendezvous_group(9 + team, 128);
        ops::after_tensor_handoff();
      }
      if (!slice) {
        const unsigned used = 32 * kBanks * route.fragment;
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
          ops::rendezvous_group(9 + team, 128);
        }
      }
      consume<false>(0, arena.value_origin + w * Layout::kWindow * args.writers.heads);
    }
  }
};
}  // namespace fsla::carry::blackwell
