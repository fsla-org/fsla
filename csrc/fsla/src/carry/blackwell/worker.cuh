// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One issuer and one or two preparation groups per fold stream.
#pragma once

#include "carry/blackwell/fold_worker.cuh"
#include "carry/blackwell/schedule.cuh"
#include "carry/blackwell/image.cuh"
#include "carry/blackwell/read_worker.cuh"

namespace fsla::carry::blackwell {

struct Snapshot {
  uint4 record;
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

template <int Levels>
struct Worker {
  CarryPrefix& arena;
  unsigned team, rank, lane, fan_bits, slice;
  const ScheduleInputs& args;
  bool issuer;
  unsigned page_epochs = 0;
  unsigned read_issued = 0;
  unsigned issued = 0, loaded = 0;

  __device__ Snapshot snapshot(const Delivery& batch, BatchHeader header, bool read, unsigned start,
                               unsigned shift) {
    const auto& payload = batch.data;
    Snapshot item{};
    item.record = ops::snapshot_shared_if(ops::smem_addr(&batch.control.instruction[lane]),
                                          lane < header.count);
    const auto word = [&](unsigned column) {
      return ops::load_shared_u32_if(
          ops::smem_addr(&payload) + 4 * TokenPayload::word(column, lane & 7), header.live(column));
    };
    if (read) {
      static_for<2>([&](auto j) {
        item.words[j] = word(16 * j + 8 * (lane / 16) + 2 * (team ^ rank) + ((lane >> 3) & 1));
      });
    } else {
      static_for<8>([&](auto j) {
        if (j == 0 || j < (8u >> shift)) item.words[j] = word(start + ((4 * j) << shift));
      });
    }
    return item;
  }

  //: Panel origins and mass geometry are fixed through the run. Only packet
  //: validity and the mass substep change the issue operands.
  struct FoldIssue {
    unsigned base, dest, value, input, panel, second, mass, selectors, steps, stride;

    __device__ static FoldIssue bind(unsigned n, unsigned destination, unsigned tensor,
                                     unsigned input, unsigned panel, unsigned selectors) {
      const auto panel_line = ops::MatrixDescriptor::local_line(panel);
      const auto selector_line = ops::MatrixDescriptor::local_line(selectors);
      return {tensor,
              ops::taken_here(tensor + n * destination),
              ops::taken_here(ops::TensorInstruction::bf16_shared(n, 128).value | 4u | (1u << 16)),
              input,
              ops::taken_here(panel_line),
              ops::taken_here(panel_line + 4 * n),
              ops::taken_here(ops::TensorInstruction::bf16_shared(8, n == 16 ? 64 : 128).value
                              | (3u << 15)),
              ops::taken_here(selector_line + 16 * (destination / 4)),
              ops::taken_here(max(1u, n / 32)),
              ops::taken_here(n < 64 ? 16u : 32u)};
    }
  };

  static constexpr int kThreads = Layout::kStreamWarps * ops::kBallotLanes;

  //: Keep read ready IDs distinct from a peer preparing fold early.
  __device__ unsigned ready_base() const { return 1 + team; }

  __device__ bool operands_ready(bool owns_issue, unsigned id) const {
    ops::before_tensor_handoff();
    if (owns_issue) {
      ops::rendezvous_group(id, kThreads);
      ops::after_tensor_handoff();
    } else {
      ops::rendezvous_arrive(id, kThreads);
    }
    return owns_issue;
  }

  //: @region fold_issue
  __device__ void accumulate(const FoldRun& run, const FoldIssue& mma, unsigned first,
                             ops::SmemAddr completion) {
    static_for<2>([&](auto pair) {
      const bool a = run.length(2 * pair) > first;
      const bool b = run.length(2 * pair + 1) > first;
      const auto mask = pair == 0 ? make_uint4(a ? 0u : ~0u, b ? 0u : ~0u, ~0u, ~0u)
                                  : make_uint4(~0u, ~0u, a ? 0u : ~0u, b ? 0u : ~0u);
      const auto operand = ops::MatrixDescriptor::mn<0>(pair ? mma.second : mma.panel, 8, 32);
      ops::accumulate_sparse({mma.dest}, {mma.input}, operand, {mma.base + FoldTiles::kState},
                             {mma.value}, mask, issuer & (a | b));
    });
    if (slice == 0) {
#pragma unroll 1
      for (unsigned m = 0; m < mma.steps; ++m) {
        const auto a =
            ops::MatrixDescriptor::mn<0>(mma.panel + 16 * (m % 2) + 512 * (m / 2), 8, mma.stride);
        const auto b =
            ops::MatrixDescriptor::mn<0>(mma.selectors + 16 * MassCell::selector(m), 8, 16);
        ops::tensor_mma_shared({mma.base + FoldTiles::mass_column(team)}, a, b, {mma.mass}, true,
                               issuer);
      }
    }
    ops::commit_tensor(completion, issuer);
  }

  //: @region fold_run
  __device__ void fold(const Snapshot& snapshot, FoldTurns turns, unsigned owners) {
    const auto broadcast = [](unsigned v) { return ops::lane_broadcast(v, 0); };
    const unsigned window = broadcast(snapshot.record.x);
    const auto run = FoldRun::decode({window, broadcast(snapshot.record.y),
                                      broadcast(snapshot.record.z), broadcast(snapshot.record.w)},
                                     fan_bits);
    const auto& in = args.writers;
    const auto& route = arena.route;
    const auto box = arena.traversal[0];
    const unsigned n = route.fragment;
    const unsigned groups = turns.groups;
    const unsigned helper = turns.first;
    const unsigned rounds = ops::warp_uniform(turns.count(run.rounds));
    if (!rounds) return;
    const unsigned pitch = ops::taken_here(owners * (route.pitch() / 16));
    const unsigned start = window * plan::CarryBlock::kMaskWords * ops::kBallotLanes;
    const unsigned origin = box.writer * args.tokens + start;
    const unsigned batch = __umulhi(box.writer, in.reciprocal);
    const unsigned rem = box.writer - batch * in.heads;
    const unsigned head = rem >= in.heads ? rem - in.heads : rem;
    const unsigned row = ((batch + (rem >= in.heads)) * args.tokens + start) * in.heads + head;

    const unsigned split = ops::warp_uniform(route.split);
    const unsigned fragment = 4 * run.destination + rank;
    const unsigned panel = ops::smem_addr(&arena) + route.base(team);
    const unsigned raw = ops::smem_addr(&arena) + route.landing(team, rank, false);
    DigitProjection<Levels, 16> projection{};
    projection.bind(box, n, fragment * n, fragment >> run.fan_bits, raw);
    auto& slot = arena.stage[team];
    const auto bar = ops::taken_here(ops::smem_addr(&slot.digits[rank]));
    const auto done = ops::taken_here(ops::smem_addr(&slot.done));
    const unsigned input = arena.tensor + FoldTiles::input_column(team, 0);
    const unsigned length = run.length(rank);
    const bool identity = length == plan::CarryBlock::kMaskWords * ops::kBallotLanes;
    const auto coords =
        ops::smem_addr(&arena) + FoldTiles::kSelectors + 1024 + 128 * (team * 4 + rank);
    const unsigned k = lane % 16;
    Expansion<Levels> expansion{};
    expansion.bind(projection, FoldPacket::position(k), identity);
    unsigned lead_mask = 0;
    static_for<Levels>([&](auto i) {
      if (i == projection.leading) lead_mask = projection.source[i].mask;
    });
    expansion.place(split, lead_mask, k, lane / 16, rank, panel + 64 * n * (rank / 2));

    const auto rows = FoldValues::Rows::bind(in, lane, slice, origin, row);
    const unsigned source_lane = ops::taken_here(FoldPacket::owner(k));
    const unsigned token = ops::taken_here(FoldPacket::position(k));
    const unsigned target = ops::taken_here(input + (rank << 21));
    const auto initial = ops::taken_here(FoldPacket::consecutive(run.first + helper, lane));
    const auto scratch = ops::taken_here(coords);
    const auto coordinate_address = ops::taken_here(scratch + 4 * ((lane + 1) >> 1));
    const auto writes_coordinate = ops::taken_here(unsigned(((lane & 3) < 2) & !identity));
    const unsigned begin = (run.first + helper) * 16;
    const unsigned step = groups * 16;
    const unsigned pair_step = FoldPacket::advance(0, groups);
    const auto packet_at = [&](unsigned turn) {
      const unsigned first = begin + turn * step;
      const unsigned count = min(16u, max(first, length) - first);
      unsigned pair = initial + turn * pair_step;
      if (!identity && count) pair = snapshot.pair(turn, lane);
      return FoldPacket{pair, first, count};
    };
    FoldTransfer<Levels> transfer;
    transfer.bind(projection, in.maps, identity);
    const auto mma = FoldIssue::bind(n, run.destination, arena.tensor, input, panel,
                                     ops::smem_addr(&arena) + FoldTiles::kSelectors);
    const auto ready = 1 + Layout::kSchedulers + team;
    const auto participants = kThreads + helper * ops::kBallotLanes;
    const unsigned limit = (run.first + run.rounds) * 16;

    auto packet = packet_at(0);
    auto pending = FoldValues::fetch(rows, packet);
    FoldValues current{};
    unsigned count = 0;
//: Each subgroup drains its previous transfer before issuing the next one in its stride.
#pragma unroll 1
    for (unsigned i = 0; i <= rounds; ++i) {
      typename Expansion<Levels>::Captured digits;
      if (i) {
        const auto free = ops::mbar_ask(done, issued ^ 1);
        current.transpose();
        ops::mbar_wait_asked(free, done, issued ^ 1);
        ops::after_tensor_handoff();
        current.publish({target});
        ops::mbar_wait_suspended(bar, loaded);
        loaded ^= 1;
        const float product = ops::lane_broadcast(current.product, source_lane);
        digits = expansion.capture(n, product, token < count);
      }
      if (i < rounds) {
        count = packet.count;
        ops::store_shared_u32_if(coordinate_address, pending.coordinate, writes_coordinate);
        ops::async_fence();
        ops::warp_sync();
        if (issuer) transfer.start(count, identity, origin + packet.first, scratch, bar);
        ops::warp_sync();
        current = pending.take();
        if (i + 1 < rounds) {
          packet = packet_at(i + 1);
          pending = FoldValues::fetch(rows, packet);
        }
      }

      if (!i) continue;
      expansion.publish(digits);
      ops::async_fence();
      ops::tensor_writes_done();
      ops::before_tensor_handoff();
      if (!rank && !helper) {
        ops::rendezvous_group(ready, kThreads);
        auto port = mma;
        auto completion = done;
        unsigned first = begin + (i - 1) * step;
        bool another = groups > 1 && first + 16 < limit;
#pragma unroll 1
        for (;;) {
          ops::after_tensor_handoff();
          accumulate(run, port, first, completion);
          if (!another) break;
          another = false;
          first += 16;
          port.input += 8 * owners;
          port.panel += pitch;
          port.second += pitch;
          completion = ops::smem_addr(&arena.stage[team + owners].done);
          ops::rendezvous_group(ready + owners, kThreads + ops::kBallotLanes);
        }
      } else {
        ops::rendezvous_arrive(ready, participants);
      }
      issued ^= 1;
    }
  }

  //: @region read_run
  __device__ void read_stripe(const Snapshot& snapshot, unsigned i, unsigned version,
                              bool wait_image) {
    const auto control = [&](unsigned x) { return ops::lane_broadcast(x, i); };
    const unsigned window = control(snapshot.record.x), fields = control(snapshot.record.y);
    const unsigned tile = control(snapshot.record.z), term = control(snapshot.record.w);
    const unsigned ref = fields & 511;
    const auto packed = ops::lane_broadcast((ref & 16) ? snapshot.words[1] : snapshot.words[0],
                                            2 * (ref & 8) + lane / 2);
    const auto rows = ReadRows::of(ref, 1 + ((fields >> 16) & 127), rank ^ team, lane, packed);

    const auto& route = arena.route;
    const auto box = arena.traversal[1];
    const unsigned start = window * Layout::kMaskWords * ops::kBallotLanes;
    const unsigned row = box.writer * args.tokens + start;
    const unsigned origin = (box.writer * args.terms + term) * args.tokens + start;
    const bool live = lane < rows.count;
    const bool active = ops::lane_any(live);
    const bool owns_issue = ops::lane_all(rank == 0);
    const unsigned token = origin + (live ? rows.id : 0);
    const auto scale = ops::load_global_u32_if(
        reinterpret_cast<const unsigned*>(args.reader_products) + token, live, 0);
    const auto smem = ops::smem_addr(&arena);
    const auto coords =
        smem + FoldTiles::kSelectors + 1024 + Layout::kCoordinates * (team * 4 + rank);
    const auto raw = smem + route.landing(team, rank, true);
    const unsigned tensor = ops::taken_here(arena.tensor);
    const unsigned partial = tensor + FoldTiles::partial_column(team);
    auto& slot = arena.stage[team];
    const unsigned inputs = ops::taken_here(tensor + FoldTiles::input_column(team, 0));
    const unsigned done = ops::taken_here(ops::smem_addr(&slot.read_done));
    const unsigned ready = ops::taken_here(ready_base());
    const auto bar = ops::smem_addr(&slot.digits[rank]);
    const unsigned n = ops::warp_uniform(route.read), band = ops::warp_uniform(route.band);
    const unsigned segment = min(n, 256u);
    const unsigned steps = min(band / 16, Layout::kReadBatch);
    const auto target = ops::taken_here(inputs + (rank << 21));
    const auto image = ops::MatrixDescriptor::local_line(smem + Layout::kPrefixBytes);
    const auto base = image + 4 * tile * n;
    const auto tiles = tile * (n >> ops::last_set(segment));
    ops::store_shared_u32_if(coords + 4 * lane, PacketRows::coordinate(origin, rows.id, live),
                             active & !rows.implicit);
    DigitProjection<Levels, 32> projection{};
    projection.bind(box, band, 0, tile, raw);

#pragma unroll 1
    for (unsigned next = 0; next <= n; next += band) {
      ReadBand<Levels> data{};
      data.width = band;
      if (next && active) {
        ops::mbar_wait_suspended(bar, loaded);
        loaded ^= 1;
        data.capture(projection, rows, lane, next - band);
      }
      if (next < n && active) {
        ops::async_fence();
        ops::warp_sync();
        if (issuer)
          projection.start(args.readers, rows.count, rows.implicit, origin + rows.first, coords,
                           bar, next);
      }

      if (!next) continue;
      const unsigned at = next - band;
      typename ReadBand<Levels>::LeadingVector first{};
      if (active) first = ReadBand<Levels>::LeadingVector::of(data.vectors[0]);
#pragma unroll 1
      for (unsigned outer = 0; outer < band; outer += max(32u, data.width)) {
        const unsigned factor = active ? data.factor(outer, args.byte_unit) : 0;
#pragma unroll 1
        for (unsigned inner = 0; inner < data.width; inner += 32) {
          const unsigned k = at + outer + inner;
          const unsigned previous = read_issued ^ 1;
          const auto free = ops::mbar_ask(done, previous);
          ops::TensorWords8 operand{};
          if (active) {
            const auto v = inner ? ReadBand<Levels>::LeadingVector::of(data.vectors[2]) : first;
            operand = v.scale(factor);
          }
          ops::mbar_wait_asked(free, done, previous);
          ops::after_tensor_handoff();
          if (!k || active) {
            ops::write_tensor_words({target}, operand);
            if (steps > 1) {
              if (active) operand = data.second(inner, outer, factor, args.byte_unit, first);
              ops::write_tensor_words({target + FoldTiles::kStage}, operand);
            }
            ops::tensor_writes_done();
          }
          if (wait_image && !k) arena.publication.acquire(version);
          if (operands_ready(owns_issue, ready)) {
            const auto part = tiles + (k >> ops::last_set(segment));
            const auto b =
                ops::MatrixDescriptor::mn<64>(base + 4 * k, ReadImage::leading(part, segment), 32);
            const auto step = ops::TensorInstruction::bf16<40>(128);
            ops::tensor_mma<0>({partial}, {inputs}, b, step, {}, k != 0, issuer, steps);
            ops::tensor_mma<1>({partial}, {inputs + FoldTiles::kStage}, {b.value + 64}, step, {},
                               true, issuer, steps);
            ops::commit_tensor(done, issuer);
          }
          read_issued ^= 1;
        }
      }
    }

    ops::mbar_wait_suspended(done, read_issued ^ 1);
    ops::after_tensor_handoff();
    if (active)
      ReadDrain::run(args, partial + (rank << 21), raw, slice, lane, rows, row,
                     __uint_as_float(scale));
  }

  //: @region instruction_delivery
  template <bool Read>
  __device__ void consume(unsigned version) {
    bool wait_image = Read;
    const unsigned groups = Read ? 1 : ops::warp_uniform(arena.route.groups);
    const unsigned owners = Read ? Layout::kSchedulers : ops::warp_uniform(arena.route.active);
    const unsigned owner = Read ? team : arena.route.owner(team);
    const FoldTurns turns{groups, unsigned(team >= owners)};
    const unsigned weight = 3 - groups;
    const unsigned start =
        Read ? 0 : ops::taken_here(FoldRun::packet(fan_bits, rank, turns.ordinal(lane / 8)));
    const unsigned shift = Read ? 0 : ops::taken_here(turns.shift(fan_bits));
    auto& page = arena.ring.stream.slots[owner][0];
    auto& ready = arena.ring.ready(owner, Read);
    unsigned epoch = (page_epochs >> unsigned(Read)) & 1;

#pragma unroll 1
    for (;;) {
      ready.acquire(epoch);
      const auto& batch = page.storage;
      const uint4 h = ops::load_shared_v4(ops::smem_addr(&batch.control.header));
      const BatchHeader header{static_cast<unsigned>(ops::warp_uniform(h.x)), h.y};
      const auto item = snapshot(batch, header, Read, start, shift);
      page.release(lane, weight);
      epoch ^= 1;
      if (!header.count) {
        if (wait_image) arena.publication.acquire(version);
        break;
      }
      if constexpr (Read) {
#pragma unroll 1
        for (unsigned i = 0; i < header.count; ++i) {
          read_stripe(item, i, version, wait_image);
          wait_image = false;
        }
      } else {
        fold(item, turns, owners);
      }
    }

    page_epochs = (page_epochs & ~(1u << unsigned(Read))) | (epoch << unsigned(Read));
    if constexpr (!Read) {
      ops::mbar_wait_suspended(ops::smem_addr(&arena.stage[team].done), issued ^ 1);
      if (groups > 1) {
        ops::before_tensor_handoff();
        ops::rendezvous_group(1 + 3 * Layout::kSchedulers + owner, 2 * kThreads);
        ops::after_tensor_handoff();
      }
    }
  }

  //: @region state_handoff
  //: Every reader observes the current version, even on an empty stream.
  __device__ void run(unsigned windows, unsigned fresh) {
    const bool prepares = ops::lane_all(team < arena.route.staffed());
#pragma unroll 1
    for (unsigned w = 0; w < windows; ++w) {
      if (w >= fresh) {
        const unsigned version = (w - fresh) & 1;
        arena.publication.reserve(version);
        ops::after_tensor_handoff();
        const StateOwner owner{team, rank, lane, slice};
        owner.publish(arena, arena.route);
        arena.publication.image.ready.publish(lane);
        consume<true>(version);
        if (w + 1 < windows)
          arena.publication.release(version, team * Layout::kStreamWarps + rank, lane);
        if (prepares) {
          owner.restore_mass(arena, arena.route);
          ops::async_fence();
          ops::before_tensor_handoff();
          ops::rendezvous_group(1 + 2 * Layout::kSchedulers + team, kThreads);
          ops::after_tensor_handoff();
        }
      }
      if (prepares) consume<false>(0);
    }
  }
};
}  // namespace fsla::carry::blackwell
