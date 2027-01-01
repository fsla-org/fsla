// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Two producer streams feed one team of matching supply and expansion ranks.
#pragma once

#include "common/carry/fold_issue.cuh"
#include "common/carry/expansion.cuh"
#include "common/carry/adjoint.cuh"
#include "common/carry/scan_worker.cuh"
#include "common/resource/stage.cuh"
#include "common/carry/schedule.cuh"
#include "common/carry/image.cuh"
#include "common/carry/read_worker.cuh"

namespace fsla::carry::blackwell {

enum class Role { kDigits, kValues, kExpand };

template <int Levels, unsigned Share, class Arguments>
struct Worker {
  static constexpr bool kScan = !std::is_same_v<Arguments, ScheduleInputs>;
  static constexpr bool kReverse = std::is_same_v<Arguments, pullback::ReverseInputs>;
  using Image = std::conditional_t<kScan, pullback::EntryImage<Share>, ReadImage<Share>>;
  using Shape = plan::CarryShapeLayout<Share>;
  using Band = ReadBand<Levels>;
  static constexpr unsigned kBanks = Shape::kBanks, kParts = Shape::kParts;
  static constexpr unsigned kRows = Shape::kReadWarp;
  static_assert(FoldTiles::kPartial + Layout::kReadTeams * (Share + 8) <= FoldTiles::kColumns - 32);
  CarryPrefix& arena;
  WorkerScratch& scratch;
  unsigned team, rank, lane, slice;
  const Arguments& args;
  bool issuer;
  WorkerScratch* pages;

  __device__ PagePair page_pair(unsigned side) const {
    const auto origin = ops::smem_addr(&arena);
    const unsigned s = team + side * Layout::kReadTeams;
    const auto first = ops::smem_addr(&arena.ring.first[s]) - origin;
    const auto second = ops::smem_addr(&pages[s].next) - origin;
    return PagePair::bind(first, second, side);
  }

  PagePair streams[2]{};
  unsigned stripe = 0;
  unsigned folded = 0, input_phase = 0;
  resource::Ring received{}, raw_fold{};

  //: One setup lane per rank. Both tables are immutable after the entry join.
  __device__ static void prepare(CarryPrefix& arena, WorkerScratch& scratch, FoldGeometry geometry,
                                 unsigned team, unsigned rank, unsigned supplier) {
    const auto& route = arena.route;
    const auto base = ops::smem_addr(&arena);
    auto& stage = arena.stage[team];
    const auto coords = base + FoldTiles::kSelectors + 1024
                        + Layout::kCoordinates * (team * Layout::kStreamWarps + rank);
    const auto ids = FoldPackets::of(geometry, rank);
    const unsigned f = route.fold_pitch;
    const unsigned region =
        kScan ? Shape::kVolume * (2 * Share + sizeof(float)) : Shape::kImageBytes;
    const unsigned depth = route.stages(f, region);
    scratch.fold[rank] = {{base + Layout::kOperandBase + 2 * team * route.panel_bytes,
                           base + Layout::kPrefixBytes + route.landing(team, supplier, f, depth),
                           ops::smem_addr(&service_edges(arena, team, supplier)),
                           ops::smem_addr(&service_edges(arena, team, rank))},
                          {arena.tensor + FoldTiles::input(team), ops::smem_addr(&stage.done[0]),
                           depth, ids.first | (ids.shift << 8)}};
    const auto owner = resource::shard_index(team, Layout::kReadTeams);
    auto& edges = arena.readers[owner];
    if constexpr (kScan) {
      const auto& scan = arena.scan;
      const auto landing = base + scan.operand + team * scan.contraction_bytes;
      scratch.read[rank] = {{landing + rank * (scan.contraction_bytes / Layout::kStreamWarps),
                             coords, ops::smem_addr(&edges.raw[rank][0]),
                             arena.tensor + scan.result + team * scan.result_stride},
                            {base + scan.seeds + team * scan.seed_bytes,
                             ops::smem_addr(&stage.read_done), rank ^ (2 * team), scan.columns}};
    } else {
      const auto input = FoldTiles::read_input(owner);
      const auto partial = arena.tensor + FoldTiles::partial_column(owner, Share);
      const auto period =
          ReadLanding::period<Levels>(arena.traversal[1], route.read, ops::last_set(route.band));
      scratch.read[rank] = {
          {base + Layout::kOperandBase
               + route.landing(owner, rank, route.read_pitch, route.read_stages()),
           coords, ops::smem_addr(&edges.raw[rank][0]), partial},
          {arena.tensor + input, ops::smem_addr(&edges.consumed), rank ^ (2 * owner),
           unsigned(ops::last_set(min(route.read, Shape::kSegment))) | (route.read_stages() << 8)
               | (period << 16)}};
    }
  }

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

  // Roles are uniform over complete warpgroups. A raw ring per supplier
  // and a scale ring per rank. The two operand phases count even masked packets.
  //: A record supplies just the displacement within each aligned line.
  //: Keep both possible row mappings across the phase, selecting one per record.
  struct LaneCut {
    Expansion<Levels, Share> relative;
    unsigned token, ordinal;
  };

  struct FoldBinding {
    LaneCut explicit_ids, consecutive;
    FoldIssue<kBanks> issue;
    unsigned ready, slice, panel_lines, coordinates;
    bool lead;
    DigitProjection<Levels, 16> gather, rectangle;
  };

  __device__ LaneCut lane_cut(const PhaseRecord& phase, const plan::CarryRoute& route,
                              bool identity) const {
    const auto bank = rank % kBanks;
    const auto part = rank / kBanks;
    const auto cut = FoldPartition::of(kBanks, part, identity);
    const auto& layout = cut.paired ? arena.paired_fold : arena.layouts[0];
    const auto off = cut.paired ? 0 : part * route.span();
    const auto lead = layout.axes[Levels - 1] & 127;
    const auto u = FoldPartition::expand_lane(lane, lead + 1, route.split);
    LaneCut result{};
    result.token = ops::taken_here(cut.row(u));
    result.ordinal = ops::taken_here(result.token << cut.paired);
    DigitProjection<Levels, 16> proj{};
    proj.use(layout, phase.address.y, 0);
    DigitTransfer<Levels> transfer{};
    static_for<Levels>([&](auto i) { transfer.raw[i] = proj.source[i].raw; });
    result.relative.bind(layout, transfer, 0, result.token, identity);
    result.relative.place(route, lead, cut.k(u), cut.leaf(u, route.span(), route.split), bank,
                          phase.address.x + 64 * (off + route.fragment * (bank / 2)));
    return result;
  }

  //: Explicit lists have at most eight rows with two banks and
  //: sixteen with four. Batch by the number of contributing ranks
  //: per bank to limit simultaneous gather operands.
  __device__ static void gather_packet(const DigitTransfer<Levels>& transfer,
                                       const unsigned (&x)[Levels], unsigned rows, unsigned coords,
                                       unsigned bar, unsigned offset, bool issue) {
    constexpr unsigned width = 4 * kParts;
    const auto groups = 1 + min((rows - 1) / width, kBanks - 1);
    ops::mbar_expect_bytes_if(bar, {groups * transfer.group_bytes}, issue);
#pragma unroll 1
    for (unsigned batch = 0; batch < kBanks; batch += kParts) {
      static_for<kParts>([&](auto part) {
        const auto g = batch + part;
        if (part && g >= groups) return;
        const auto ids = ops::load_shared_v4(coords + 16 * g);
        static_for<Levels>([&](auto i) {
          const auto stride =
              i == Levels - 1 ? transfer.leading_stride : DigitTransfer<Levels>::group_stride(16);
          if (issue)
            ops::stage_four_rows(transfer.raw[i] + offset + g * stride, transfer.handle[i], x[i],
                                 ids, bar);
        });
      });
      if (batch + kParts >= groups) break;
    }
  }

  __device__ void fold_digits(unsigned payload, const PhaseRecord& phase,
                              const FoldBinding& binding, FoldPackets ids, unsigned writer,
                              unsigned digits, const FoldRun& run, unsigned length, bool identity,
                              unsigned pitch) {
    const auto cut = FoldPartition::of(kBanks, rank / kBanks, false);
    const auto lane_row = ops::taken_here(2 * (lane >> 2) + (lane & 1));
    const auto coord = ops::taken_here(binding.coordinates + 4 * (lane_row >> cut.paired));
    const bool supplies = ops::taken_here(unsigned(cut.supplies(lane)));
    const auto pos = ops::taken_here(lane_row & ~cut.paired);
    const auto shift = ops::taken_here((lane_row & 1) * 16);
    //: The starting column is below four. Only the repeated offset
    //: can cause packet bit two to swap the two ID lines.
    const auto id_lane = ops::taken_here(payload + ids.first * 32 + (lane & 12));
    const auto swap = ops::taken_here(lane & 16);
    const auto id_step = ops::taken_here(32u << ids.shift);

    const auto proj = identity ? binding.rectangle : binding.gather;
    DigitTransfer<Levels> transfer{};
    transfer.bind(proj, args.writers.maps, identity);

    //: Every identity packet covers both sides, including the last.
    const auto end = min(run.first + run.rounds, (length + 15 - cut.side) >> 4);
    unsigned packet_byte = 0;
#pragma unroll 1
    for (unsigned packet = run.first; packet < end; ++packet) {
      const auto left = length - cut.side - 16 * packet;
      const auto ordinal = raw_fold.stage();
      const unsigned raw = ops::taken_here(phase.address.w + sizeof(resource::Credit) * ordinal);
      if (!identity) {
        const auto displacement = packet_byte + (((packet_byte >> 3) & 16) ^ swap);
        const auto pair = ops::load_shared_u32(id_lane + displacement);
        packet_byte += id_step;
        const auto id = (pair >> shift) & 65535u;
        ops::store_shared_u32_if(coord, PacketRows::coordinate(writer, id, pos < left), supplies);
      }
      resource::Credit::reserve(raw + offsetof(resource::Credit, free), raw_fold.parity());
      ops::async_fence();
      ops::warp_sync();
      unsigned x[Levels];
      static_for<Levels>([&](auto i) { x[i] = (digits >> (8 * i)) & 240u; });
      const auto bar = raw + offsetof(resource::Credit, ready);
      if (identity) {
        if (issuer)
          transfer.start(x, 16, true, writer + 16 * packet, binding.coordinates, bar,
                         ordinal * pitch);
      } else {
        gather_packet(transfer, x, left, binding.coordinates, bar, ordinal * pitch, issuer);
      }
      ops::warp_sync();
      raw_fold.advance(phase.control.z);
    }
  }

  __device__ void fold_panel(const PhaseRecord& phase, const plan::CarryRoute& route,
                             const FoldBinding& binding, const FoldRun& run, unsigned length,
                             bool identity, FoldPartition cut, unsigned digits) {
    const auto pitch = route.fold_pitch / Layout::kStreamWarps;
    const auto edge = phase.address.w;
    const auto& side = identity ? binding.consecutive : binding.explicit_ids;
    auto expansion = side.relative;
    const auto token_ordinal = side.ordinal;
    const auto token_scale =
        ops::taken_here(edge + offsetof(ServiceEdges, product) + 4 * side.token);
    // The displacement is a multiple of the projected extent. The
    // low two bits select a byte without carrying into the word address.
    expansion.leading += (digits >> (8 * (Levels - 1))) & 15u;
    static_for<Levels - 1>([&](auto i) {
      const unsigned displacement = (digits >> (8 * i)) & 15u;
      expansion.other[i].base += displacement & 12u;
      expansion.picks[i] += (displacement & 3u) * 0x11u;
    });

    auto mma = binding.issue;
    mma.dest += run.destination * route.fragment;
    if constexpr (kReverse) {
      mma.mass_slot = arena.scan.mass + 8 * run.destination;
    } else {
      mma.selectors = ops::taken_here(mma.selectors + 16 * (run.destination / 4));
      mma.mass_slot = run.destination % Layout::kSchedulers;
    }

    struct Port {
      unsigned index, done, tag, target, factor;
    };

    const auto bind = [&](unsigned slot) {
      return Port{
          slot, ops::taken_here(phase.control.y + slot * 8), ops::taken_here(binding.ready + slot),
          ops::taken_here(slot * route.panel_bytes),
          ops::taken_here(edge + offsetof(ServiceEdges, scale) + sizeof(resource::Credit) * slot)};
    };
    const auto slot0 = ops::taken_here(Ports::stage(folded));
    const auto a = bind(slot0), b = bind(ops::taken_here(slot0 ^ 1));
    const auto packet = [&](Port slot, unsigned parity, unsigned first, int left) {
      const auto ordinal = raw_fold.stage();
      const unsigned raw = ops::taken_here(phase.address.z + sizeof(resource::Credit) * ordinal);
      typename Expansion<Levels, Share>::Captured capture{};
      //: Empty ranks zero their capture without touching the raw ring.
      if (left > 0)
        resource::Credit::acquire(raw + offsetof(resource::Credit, ready), raw_fold.parity());
      expansion.capture(capture, int(token_ordinal) < left, ops::taken_here(pitch * ordinal));
      if (left > 0) {
        resource::Credit::release(raw + offsetof(resource::Credit, free), issuer);
        raw_fold.advance(phase.control.z);
      }
      resource::Credit::acquire(slot.factor + offsetof(resource::Credit, ready), parity);
      const auto scale = ops::load_shared_u32(token_scale + 64 * slot.index);
      resource::Credit::release(slot.factor + offsetof(resource::Credit, free), issuer);
      expansion.template publish<true>(capture, route.span(), __uint_as_float(scale), slot.target,
                                       route.span() >= 16 || lane < 16, slot.done, parity ^ 1);
      ops::async_fence();
      if (operands_ready(binding.lead, slot.tag, 256)) {
        auto port = mma;
        port.input += slot.index * 8;
        port.panel += slot.index * binding.panel_lines;
        port.second += slot.index * binding.panel_lines;
        if constexpr (kReverse)
          port.selectors += slot.index * (pullback::SignedSelector::kStage / 16);
        port.template issue<kReverse>(run, first, binding.slice, issuer);
        ops::commit_tensor(slot.done, issuer);
      }
    };
    //: The second visit crosses a lap only when the first uses port one.
    unsigned parity = ops::taken_here(Ports::parity(folded));
    unsigned at = run.first * 16;
    int remaining = int(length) - int(at + cut.side);
#pragma unroll 1
    for (unsigned j = 0; j < run.rounds; j += 2, at += 32, remaining -= 32) {
      packet(a, parity, at, remaining);
      if (j + 1 < run.rounds) packet(b, parity ^ slot0, at + 16, remaining - 16);
      parity ^= 1;
    }
    folded += run.rounds;
  }

  struct ValueBinding {
    const void* values;
    const unsigned* products;
    unsigned token_stride, value, odd_value, scale, paired_scale;
    unsigned store, paired_store;
    unsigned first, flip, input, ready;
  };

  __device__ ValueBinding bind_values(const PhaseRecord& phase, unsigned row) const {
    const auto rows =
        FoldValues::Rows::bind(args.writers, lane, slice * kParts + rank / kBanks, row);
    const auto base = phase.address.w + offsetof(ServiceEdges, product);
    const unsigned even = ops::taken_here(rows.value < 16 ? rows.value : Layout::kWindow);
    const bool supplies = rows.scale < 16;
    const bool paired = supplies && ((rows.scale & 1) == rank / kBanks);
    //: token_rows_fit and 64-token tiles bound heads * channels below 2^32.
    return {ops::gather_wide_here(rows.base, rows.first, rows.stride),
            rows.products,
            ops::taken_here(rows.heads * (rows.stride / 2)),
            even,
            ops::taken_here(even + 1),
            ops::taken_here(supplies ? rows.scale : Layout::kWindow),
            ops::taken_here(paired ? rows.scale : Layout::kWindow),
            ops::taken_here(unsigned(base + 4 * rows.scale)),
            ops::taken_here(unsigned(base + 4 * (rows.scale >> 1))),
            ops::taken_here(FoldPacket::consecutive(0, lane)),
            ops::taken_here(lane & 16),
            ops::taken_here(phase.control.x + (rank << 21)),
            ops::taken_here(1 + 2 * team)};
  }

  __device__ void fold_values(unsigned payload, const PhaseRecord& phase, const FoldRun& run,
                              FoldPackets ids, FoldPartition cut, unsigned length, unsigned writer,
                              const ValueBinding& rows, unsigned source) {
    const auto rounds = run.rounds;
    const auto edge = phase.address.w;
    const auto scale_store = cut.paired ? rows.paired_store : rows.store;
    const auto scale = cut.paired ? rows.paired_scale : rows.scale;
    const auto products = kScan ? nullptr : ops::gather_wide_here(rows.products, writer, 4u);
    //: A rank can run out of rows before the rest of the team.
    auto left = int(length) - int(run.first * 16);
    const auto explicit_ids = ops::taken_here(unsigned(length != Layout::kWindow));
    const auto stride = ops::taken_here(32u << ids.shift);
    const auto id_base = ops::taken_here(payload + ids.first * 32 + (lane & 12));
    const auto flip = rows.flip;
    auto pair = FoldPacket::advance(rows.first, run.first);
    constexpr unsigned first_slot = 0, second_slot = 1;
    const auto factor = [&](unsigned slot) {
      return ops::taken_here(
          unsigned(edge + offsetof(ServiceEdges, scale) + sizeof(resource::Credit) * slot));
    };
    const auto first_factor = factor(first_slot), second_factor = factor(second_slot);
    const auto first_done = ops::taken_here(phase.control.y + 8 * first_slot);
    const auto second_done = ops::taken_here(phase.control.y + 8 * second_slot);
    auto parity = ops::taken_here(Ports::parity(folded));

    struct Pending {
      uint4 low, high, low_tail, high_tail;
      unsigned factors[kScan ? Levels : 1], selector;
    };

    const auto fetch = [&](unsigned word, int count) {
      //: Live IDs are below 4096. A live odd entry always has a live even neighbour.
      const unsigned doubled = word << 1;
      const unsigned even = doubled & 65535, odd = doubled >> 16;
      const auto id = (scale & 1) ? odd : even;
      Pending pending{};
      const auto load = [&](unsigned token, unsigned ordinal, uint4& tail) {
        if constexpr (kReverse) {
          const auto channels = args.writers.channels;
          const auto part = slice * kParts + rank / kBanks;
          const auto column = FoldLane::at(lane, part, channels).column;
          const bool live = int(ordinal) < count;
          const auto* ptr = static_cast<const float*>(
              ops::gather_wide_here(args.dn + column, writer + (token >> 1), 4 * channels));
          const auto front = ops::load_global_vector_if(ptr, live);
          tail = ops::load_global_vector_if(ptr + 4, live);
          return front;
        } else {
          const auto* p = ops::gather_wide_here(rows.values, token, rows.token_stride);
          return ops::load_global_vector_if(p, int(ordinal) < count);
        }
      };
      pending.low = load(even, rows.value, pending.low_tail);
      pending.high = load(odd, rows.odd_value, pending.high_tail);
      unsigned selector = 0;
      if constexpr (kReverse) {
        selector = pullback::SignedSelector::capture(
            args.dd, writer, rank, kBanks, {word, 0, slice ? 0u : unsigned(max(0, count))});
      }
      pending.selector = selector;
      if constexpr (kScan) {
        static_for<Levels>([&](auto i) {
          const auto* src = kReverse ? args.read_scale[i] : args.write_scale[i];
          const auto* ptr =
              static_cast<const unsigned*>(ops::gather_wide_here(src, source + (id >> 1), 4u));
          pending.factors[i] = ops::load_global_u32_if(ptr, int(scale) < count, 0);
        });
      } else {
        const auto* ptr = static_cast<const unsigned*>(ops::gather_wide_here(products, id, 2u));
        pending.factors[0] = ops::load_global_u32_if(ptr, int(scale) < count, 0);
      }
      return pending;
    };

    const auto publish = [&](Pending pending, unsigned slot, unsigned parity, unsigned credit,
                             unsigned done) {
      float product = __uint_as_float(pending.factors[0]);
      if constexpr (kScan) {
        product = __fmul_rn(args.unit, product);
        static_for<Levels - 1>(
            [&](auto i) { product = __fmul_rn(product, __uint_as_float(pending.factors[i + 1])); });
      }
      ops::store_shared_u32_if(scale_store + 64 * slot, __float_as_uint(product), scale < 16);
      //: Credit::publish selects zero. Only the elected issuer gets that rank.
      resource::Credit::publish(credit + offsetof(resource::Credit, ready), unsigned(!issuer));
      //: This slot cannot complete again before our operand arrival.
      const auto passed = ops::mbar_test(done, parity ^ 1);
      FoldValues v{pending.low, pending.high};
      if constexpr (kReverse) {
        v.low = FoldValues::seed(pending.low, pending.low_tail);
        v.high = FoldValues::seed(pending.high, pending.high_tail);
      }
      v.transpose();
      ops::mbar_wait_asked(passed, done, parity ^ 1);
      ops::after_tensor_handoff();
      if constexpr (kReverse) {
        if (!slice) {
          using Selector = pullback::SignedSelector;
          const auto base = ops::smem_addr(&arena) + arena.scan.selectors;
          Selector::publish(base + team * Selector::kTeam + slot * Selector::kStage, rank,
                            arena.route.fragment, pending.selector);
          ops::async_fence();
        }
      }
      v.publish({rows.input + 8 * slot});
      ops::tensor_writes_done();
      operands_ready(false, rows.ready + slot, 256);
    };

    //: Peel a pending slot one to keep both port addresses fixed in each burst.
    unsigned j = 0;
    if (Ports::stage(folded)) {
      auto head = pair;
      if (explicit_ids && left > 0) head = ops::load_shared_u32(id_base + flip);
      resource::Credit::reserve(second_factor + offsetof(resource::Credit, free), parity);
      publish(fetch(head, left), second_slot, parity, second_factor, second_done);
      ++j;
      pair = FoldPacket::advance(pair, 1);
      left -= 16;
      parity ^= 1;
    }
    auto step = j * stride;
#pragma unroll 1
    for (unsigned n = (rounds - j) >> 1; n;
         --n, step += 2 * stride, pair = FoldPacket::advance(pair, 2), left -= 32) {
      auto a = pair, b = FoldPacket::advance(pair, 1);
      if (explicit_ids && left > 0) {
        const auto address = id_base + step + (((step >> 3) & 16) ^ flip);
        a = ops::load_shared_u32(address);
        if (left > 16) {
          const auto next = step + stride;
          b = ops::load_shared_u32(id_base + next + (((next >> 3) & 16) ^ flip));
        }
      }
      //: Reserve before issue to keep the first scale store in the load block.
      resource::Credit::reserve(first_factor + offsetof(resource::Credit, free), parity);
      const auto x = fetch(a, left);
      const auto y = fetch(b, left - 16);
      publish(x, first_slot, parity, first_factor, first_done);
      resource::Credit::reserve(second_factor + offsetof(resource::Credit, free), parity);
      publish(y, second_slot, parity, second_factor, second_done);
      parity ^= 1;
    }
    if (Ports::stage(folded + rounds)) {
      if (explicit_ids && left > 0) {
        pair = ops::load_shared_u32(id_base + step + (((step >> 3) & 16) ^ flip));
      }
      resource::Credit::reserve(first_factor + offsetof(resource::Credit, free), parity);
      publish(fetch(pair, left), first_slot, parity, first_factor, first_done);
    }
    folded += rounds;
  }

  template <Role R>
  __device__ void fold(unsigned payload, const PhaseRecord& phase, const plan::CarryRoute& route,
                       const ValueBinding& value, const FoldBinding& binding) {
    if constexpr (R == Role::kDigits)
      if (phase.address.z != phase.address.w) return;
    const auto addr = payload - offsetof(Delivery, data);
    const auto work = ops::load_shared_v4(addr + offsetof(InstructionBatch, work));
    const auto writer = work.x;
    const auto run = FoldRun::decode(work);
    unsigned source = writer;
    if constexpr (kReverse && R != Role::kExpand)
      source += (arena.traversal[0].writer * (args.terms - 1) + run.term) * args.tokens;
    const auto bank = rank % kBanks;
    const auto part = rank / kBanks;
    const auto length = run.length(bank);
    const auto identity = length == Layout::kWindow;
    const auto cut = FoldPartition::of(kBanks, part, identity);
    // S32 has one part per bank. S64 has two and the minimum
    // fragment is 16. Every part starts inside its bank.
    static_assert(kBanks == 2 || kBanks == 4);
    unsigned digits = 0;
    if constexpr (R != Role::kValues) {
      const auto field = cut.paired ? bank : rank;
      digits = ops::load_shared_u32(addr + offsetof(InstructionBatch, operands) + 4 * field);
    }
    if constexpr (R == Role::kExpand) Page::release(addr, issuer);

    const auto ids = FoldPackets{phase.control.w & 255, phase.control.w >> 8};
    if constexpr (R == Role::kDigits) {
      fold_digits(payload, phase, binding, ids, source, digits, run, length, identity,
                  route.fold_pitch / Layout::kStreamWarps);
    } else if constexpr (R == Role::kExpand) {
      fold_panel(phase, route, binding, run, length, identity, cut, digits);
    } else {
      fold_values(payload, phase, run, ids, cut, length, writer, value, source);
    }
  }

  using Ports = resource::Stages<2>;

  __device__ unsigned owner() const { return resource::shard_index(team, Layout::kReadTeams); }

  //: The transfer is the only writer of ready. Each raw credit is reused
  //: after the last band dependent on that particular transfer.
  __device__ void send(const DigitTransfer<Levels>& transfer, uint4 at, ReadRows rows,
                       unsigned origin, const PhaseRecord& phase, unsigned pitch) {
    const auto slot = received.stage();
    const auto edge = phase.address.z + slot * sizeof(resource::Credit);
    resource::Credit::reserve(edge + offsetof(resource::Credit, free), received.parity());
    ops::async_fence();
    ops::warp_sync();
    if (issuer) {
      const unsigned fields[4] = {at.x, at.y, at.z, at.w};
      unsigned x[Levels];
      static_for<Levels>([&](auto j) { x[j] = fields[j]; });
      transfer.start(x, rows.count, rows.implicit, origin + rows.first, phase.address.y, edge,
                     pitch * slot);
    }
    ops::warp_sync();
    received.advance(kScan ? 2u : (phase.control.w >> 8) & 255u);
  }

  __device__ static ReadRun command(const Snapshot& item, unsigned i, unsigned quarter) {
    auto r = ReadRun::decode(item.field(i, quarter));
    --r.last;
    return r;
  }

  //: @region read_supply
  template <bool Digit>
  __device__ void supply(const Snapshot& item, unsigned count, const PhaseRecord& phase,
                         const DigitProjection<Levels, kRows>& projection,
                         const plan::CarryRoute& route, const ReadDrain::Binding& drain) {
    const auto implicit =
        ops::lane_all(ReadRun::decode(item.field(0, 0)).ref >= InstructionBatch::kPackets);
    DigitTransfer<Levels> transfer{};
    transfer.bind(projection, args.readers, implicit);
    const auto common = ops::load_shared_u64(item.payload - sizeof(InstructionBatch) + 8);
    const auto origin = common.x;
    const auto row = common.y;
    const auto quarter = phase.control.z;
    const unsigned pitch = route.read_pitch / Layout::kStreamWarps;
    const unsigned band = route.band;
    const unsigned bands = route.read >> ops::last_set(band);
    const unsigned period = phase.control.w >> 16;

    //: Each explicit stripe occupies eight packets. The line permutation
    //: and the lane's halfword within that stripe stay fixed.
    constexpr unsigned packets = kRows / InstructionBatch::kPacket;
    constexpr unsigned step = 4 * packets;
    const auto id =
        TokenPayload::word(quarter * packets + lane / InstructionBatch::kPacket, (lane >> 1) & 7);
    const unsigned address = ops::taken_here(item.payload + 4 * id);
    const unsigned shift = (lane & 1) * 16;
    const unsigned thread = ops::taken_here(lane);
    unsigned i = 0, rep = 0;
#pragma unroll 1
    do {
      ReadRun run{};
      ReadRows rows{};
      unsigned scale = 0;
      {
        run = command(item, i, quarter);
        const auto ref = run.ref + rep * step;
        const auto length = ops::taken_here(rep + 1 == run.repeats ? run.last : kRows);
        const auto live = thread < length;
        const auto first = (ref - InstructionBatch::kPackets) * InstructionBatch::kPacket;
        unsigned token = first + thread;
        if (!implicit) {
          const auto offset = (ref & ~(step - 1)) * 32;
          const auto pair = ops::load_shared_u32_if(address + offset, live);
          token = (pair >> shift) & 65535;
        }
        rows = {length, first, token, implicit};
        if constexpr (!Digit) {
          scale = ops::load_global_u32_if(drain.products + origin + (live ? rows.id : 0), live, 0);
          resource::Credit::acquire(drain.release - offsetof(resource::Credit, free), stripe & 1);
          ++stripe;
          ops::after_tensor_handoff();
          ReadDrain::run<Share>(drain, thread, rows, row, __uint_as_float(scale));
        } else {
          ops::store_shared_u32_if(phase.address.y + 4 * thread,
                                   PacketRows::coordinate(origin, rows.id, live),
                                   rows.count != 0 && !implicit);
          if (rows.count)
            send(transfer, {item.field(i, 4), item.field(i, 5), item.field(i, 6), item.field(i, 7)},
                 rows, origin, phase, pitch);
        }
      }
      if constexpr (Digit)
        if (rows.count && period < bands) {
          auto entries = ops::smem_addr(arena.bands + run.tile * bands);
#pragma unroll 1
          for (unsigned j = period; j < bands; j += period) {
            const auto x = ops::load_shared_u32(entries + sizeof(uint4) * j);
            send(transfer, {x & 240u, (x >> 8) & 240u, (x >> 16) & 240u, (x >> 24) & 240u}, rows,
                 origin, phase, pitch);
          }
        }
      if (++rep == run.repeats) {
        ++i;
        rep = 0;
      }
    } while (i < count);
  }

  // Bound once per phase. The occupied rows, TMA origin and repeat
  // position stay with the instruction. No phase state spans a join.
  struct ReadBinding {
    unsigned join, width, steps, stride, mask, quarter, issue;
    float unit;
    unsigned leading, outside, gap;
  };

  __device__ ReadBinding bind_read(const PhaseRecord& phase,
                                   const DigitProjection<Levels, kRows>& projection,
                                   const plan::CarryRoute& route) const {
    const unsigned width = ops::warp_uniform(projection.bytes - 16 * (Levels - 1));
    const unsigned steps = ops::warp_uniform(FoldTiles::read_steps(route.band));
    const unsigned raw = projection.source[0].raw;
    return {ops::taken_here(2 + owner()),
            width,
            steps,
            ops::taken_here(16 * steps),
            ops::taken_here(route.band - 1),
            ops::taken_here(rank << 21),
            unsigned(ops::lane_all(phase.control.z == 3)),
            __uint_as_float(ops::warp_uniform(__float_as_uint(args.byte_unit))),
            ops::taken_here(raw + 32 * kRows * (Levels - 1) + width * lane),
            ops::taken_here(raw + 16 * lane),
            ops::taken_here((lane & ~3u) * 16)};
  }

  //: @region read_run
  __device__ void expand(const Snapshot& item, unsigned count, const PhaseRecord& phase,
                         const DigitProjection<Levels, kRows>& projection, unsigned version,
                         bool wait_image, const plan::CarryRoute& route, const ReadBinding& shape) {
    const unsigned pitch = route.read_pitch / Layout::kStreamWarps;
    const unsigned band = route.band;
    const unsigned n = route.read;
    const unsigned quarter = phase.control.z;
    const bool owns_issue = shape.issue;
    const auto& result = arena.readers[owner()].result;
    const auto join = shape.join;
    const auto lead_mask = Band::lead_mask(projection);
    const unsigned width = shape.width;
    const auto shift = ops::last_set(width) - 2;
    const unsigned steps = shape.steps;

    const auto stride = shape.stride;
    const unsigned tuples = ops::warp_uniform(stride >> (shift + 2));
    const auto band_mask = shape.mask;

    const auto step = ops::TensorInstruction::bf16<Share + plan::CarryLayout::kDen>(4 * kRows);
    const auto quarter_base = shape.quarter;
    DigitPrefix<Levels> prefix{};
    prefix.bind(projection.source);
    Band data{};
    data.width = width;
    typename Band::LeadingVector first{}, second{};
    typename Band::template Factors<unsigned> factors{};
    unsigned i = 0, rep = 0;
#pragma unroll 1
    do {
      const auto run = command(item, i, quarter);
      const auto length = rep + 1 == run.repeats ? run.last : kRows;
      const unsigned live = length;
      const bool active = ops::lane_any(lane < live);
      const unsigned tile = run.tile * n;
      auto descriptor = ops::load_shared_u32_if(
          ops::smem_addr(&arena.descriptors[tile >> (phase.control.w & 255)]), owns_issue);
      auto cursor = ops::smem_addr(arena.bands + (tile >> ops::last_set(band)));
      data.live = lane < live;
      const unsigned gap = run.ref >= InstructionBatch::kPackets ? 0u : shape.gap;
      const unsigned leading = shape.leading + (width < 32 ? gap : 0);
      const unsigned outside = shape.outside + gap;
      unsigned k = 0;
      const unsigned done = phase.control.y;
      const unsigned input = phase.control.x;
#pragma unroll 1
      do {
        const unsigned end = k + band;
        if (active) {
          const auto entry = ops::load_shared_v4(cursor);
          cursor += sizeof(uint4);
          if (ReadLanding::starts(entry.x)) {
            const auto slot = received.stage();
            const auto edge = phase.address.z + sizeof(resource::Credit) * slot;
            resource::Credit::acquire(edge, received.parity());
            data.leading = leading + slot * pitch;
            data.outside = outside + slot * pitch;
            data.capture_leading();
            //: Later bands select their octets from the captured rows.
            //: No further access to this landing is needed.
            data.capture_outside();
            resource::Credit::release(edge + offsetof(resource::Credit, free), issuer);
            received.advance(kScan ? 2u : (phase.control.w >> 8) & 255u);
            first = Band::LeadingVector::of(data.vectors[0]);
            second = width < 32 ? first : Band::LeadingVector::of(data.vectors[1]);
          }
          data.select_band(entry);
        }
#pragma unroll 1
        do {
          const auto parity = input_phase ^ 1;
          if (active) {
            if (!(k & lead_mask))
              factors = data.factors((k & band_mask) >> shift, shape.unit, k, width, stride, tuples,
                                     prefix, [](float f) { return ops::pack_bf16x2(f, f); });
            static_for<2>([&](auto half) {
              if (half && steps <= 2) return;
              const auto factor = half ? factors.c : factors.a;
              const auto high = half ? factors.d : factors.b;
              //: Leave the result of the collective probe independent of the
              //: multiplies. Only a failed probe takes the suspended wait.
              bool passed = true;
              if constexpr (!half) passed = ops::lane_all(ops::mbar_test(done, parity));
              ops::TensorWords16 pair;
              const bool upper = half != 0 && width == 2 * FoldTiles::kReadColumns;
              const auto fill = [&](const typename Band::LeadingVector& a,
                                    const typename Band::LeadingVector& b) {
                const auto lo = a.scale(factor);
                const auto hi = b.scale(high);
                static_for<8>([&](auto j) {
                  pair.values[j] = lo.values[j];
                  pair.values[j + 8] = hi.values[j];
                });
              };
              if (upper)
                fill(Band::LeadingVector::of(data.vectors[2]),
                     Band::LeadingVector::of(data.vectors[3]));
              else
                fill(first, second);
              if constexpr (!half) {
                if (!passed) ops::mbar_wait_suspended(done, parity);
                ops::after_tensor_handoff();
              }
              ops::write_tensor_words({input + quarter_base + 16 * half}, pair);
            });
            ops::tensor_writes_done();
          } else {
            ops::mbar_wait_suspended(done, parity);
            ops::after_tensor_handoff();
            if (!k) {
              //: Clear the private allocation once, including any unused columns.
              static_for<2>([&](auto half) {
                ops::write_tensor_words({input + quarter_base + 16 * half}, ops::TensorWords16{});
              });
              ops::tensor_writes_done();
            }
          }
          if (operands_ready(owns_issue, join, 128)) {
            if (!k) {
              if (wait_image) arena.publication.acquire(version);
              result.reserve(stripe & 1);
              ops::after_tensor_handoff();
            }
            //: No burst straddles the mass descriptor boundary.
            static_assert(Shape::kSegment % (2 * FoldTiles::kReadColumns) == 0);
            const auto matrix = [&](unsigned i) {
              return ops::MatrixDescriptor::mn<2 * Share>(descriptor + 2 * Share * i, 0, Share);
            };
            ops::tensor_mma<0>({phase.address.w}, {input}, matrix(0), step, {}, k != 0, issuer, 1);
            ops::tensor_mma<1>({phase.address.w}, {input + 8}, matrix(1), step, {}, true, issuer,
                               steps);
            if (steps == 4) {
              ops::tensor_mma<0>({phase.address.w}, {input + 16}, matrix(2), step, {}, true, issuer,
                                 1);
              ops::tensor_mma<0>({phase.address.w}, {input + 24}, matrix(3), step, {}, true, issuer,
                                 1);
            }
            descriptor = ReadImage<Share>::advance(descriptor, ops::taken_here(k) + stride, stride);
            ops::commit_tensor(done, issuer);
          }
          input_phase ^= 1;
          k += stride;
        } while (k < end);
      } while (k < n);
      //: Same thread as the whole chain. Only this commit authorizes capture.
      if (owns_issue) ops::commit_tensor(ops::smem_addr(&result.ready), issuer);
      ++stripe;
      wait_image = false;
      if (++rep == run.repeats) {
        ++i;
        rep = 0;
      }
    } while (i < count);
  }

  //: @region instruction_delivery
  template <bool Read, Role R>
  __device__ void consume(unsigned version, unsigned row = 0) {
    const auto& record = Read ? scratch.read[rank] : scratch.fold[rank];
    const PhaseRecord phase{ops::load_shared_v4(ops::smem_addr(&record.address)),
                            ops::load_shared_v4(ops::smem_addr(&record.control))};
    DigitProjection<Levels, kRows> projection{};
    if constexpr (Read && !kScan)
      projection.use(arena.layouts[1], ops::taken_here(phase.address.x), 0);

    // Carry the phase snapshot across all pages, including credit waits.
    const auto route = arena.route;
    const auto tensor = arena.tensor;
    FoldBinding binding{};
    if constexpr (!Read && R == Role::kDigits) {
      binding.coordinates = scratch.read[rank].address.y;
      binding.gather.use(kBanks == 2 ? arena.paired_fold : arena.layouts[0], phase.address.y, 0);
      binding.rectangle.use(arena.layouts[0], phase.address.y, 0);
    }
    if constexpr (!Read && R == Role::kExpand) {
      const unsigned selectors = kReverse
                                     ? arena.scan.selectors + team * pullback::SignedSelector::kTeam
                                     : FoldTiles::kSelectors;
      binding.issue = FoldIssue<kBanks>::bind(route, 0, tensor, phase.control.x, phase.address.x,
                                              ops::smem_addr(&arena) + selectors);
      auto& mma = binding.issue;
      mma.value = ops::taken_here(mma.value);
      mma.mass = ops::taken_here(mma.mass);
      mma.stride = ops::taken_here(mma.stride);
      mma.panel = ops::taken_here(unsigned(ops::MatrixDescriptor::mn<0>(mma.panel, 8, 32).value));
      mma.second = ops::taken_here(unsigned(ops::MatrixDescriptor::mn<0>(mma.second, 8, 32).value));
      mma.selectors =
          ops::taken_here(unsigned(ops::MatrixDescriptor::mn<0>(mma.selectors, 8, 16).value));
      binding.panel_lines = ops::taken_here(route.panel_bytes / 16);
      binding.lead = ops::lane_all(rank == team);
      binding.ready = ops::warp_uniform(1 + 2 * team);
      binding.slice = ops::taken_here(slice);
      binding.explicit_ids = lane_cut(phase, route, false);
      binding.consecutive = lane_cut(phase, route, true);
    }
    ValueBinding values{};
    if constexpr (!Read && R == Role::kValues) values = bind_values(phase, row);
    ReadDrain::Binding drain{};
    if constexpr (Read && !kScan && R == Role::kValues) {
      const auto result = ops::smem_addr(&arena.readers[owner()].result.free);
      drain = ReadDrain::bind<Share>(args, phase.address.w + (rank << 21), slice, lane, result);
    }
    ReadBinding shape{};
    if constexpr (Read && !kScan && R == Role::kExpand) shape = bind_read(phase, projection, route);
    bool wait_image = Read;
    const unsigned index = Read ? ops::taken_here(4 * lane) : 0u;
    const unsigned limit =
        R == Role::kDigits || lane < 16 ? (lane % 16) >> 2 : InstructionBatch::kRuns;

    auto cur = streams[0], other = streams[1];
    const auto origin = ops::smem_addr(&arena);
    bool paired = Read || route.workers == Layout::kSchedulers;
    bool next;
#pragma unroll 1
    do {
      const auto addr = ops::taken_here(cur.address(origin));
      Page::acquire(addr, cur.parity());
      const auto count = ops::warp_uniform(ops::load_shared_u32(addr));
      if (count) {
        const unsigned payload = addr + offsetof(Delivery, data);
        if constexpr (Read) {
          const Snapshot item{ops::load_shared_u32_if(
                                  addr + offsetof(InstructionBatch, work) + index, limit < count),
                              payload};
          if constexpr (kScan) {
            pullback::Contraction<Levels, Share, kReverse, Worker> service{*this};
            service.template run<R == Role::kDigits, R == Role::kValues>(item, count, phase,
                                                                         version, wait_image);
          } else {
            if constexpr (R == Role::kExpand) Page::release(addr, issuer);
            if constexpr (R != Role::kExpand)
              supply<R == Role::kDigits>(item, count, phase, projection, route, drain);
            else
              expand(item, count, phase, projection, version, wait_image, route, shape);
            wait_image = false;
          }
        } else
          fold<R>(payload, phase, route, values, binding);
      }
      if constexpr (R != Role::kExpand || (Read && kScan))
        Page::release(addr, issuer);
      else if (!count)
        Page::release(addr, issuer);
      cur.advance();
      if (paired) {
        auto temp = cur;
        cur = other;
        other = temp;
      }
      next = paired || count;
      paired = paired && count;
    } while (next);
    streams[0] = cur.stream() ? other : cur;
    streams[1] = cur.stream() ? cur : other;
    if constexpr (Read) {
      if (wait_image && R == Role::kExpand && phase.control.z == 3)
        arena.publication.acquire(version);
    } else if constexpr (R == Role::kExpand) {
      const auto last = folded - 1;
      ops::mbar_wait_suspended(phase.control.y + 8 * Ports::stage(last), Ports::parity(last));
      ops::after_tensor_handoff();
    }
  }

  //: Producers remain outside the phase join and can fill future pages.
  __device__ static void join_workers() {
    ops::async_fence();
    ops::before_tensor_handoff();
    ops::rendezvous_group(15, Layout::Teams::kParticipants * ops::kBallotLanes);
    ops::after_tensor_handoff();
  }

  //: @region state_handoff
  template <Role R>
  __device__ void run(unsigned windows, unsigned fresh, unsigned physical) {
    const auto& route = arena.route;
    streams[0] = page_pair(0);
    streams[1] = page_pair(1);
    const WindowPhases phases{team, unsigned(ops::warp_uniform(route.workers)), fresh};

    const StateOwner<Share, Image> owner{physical, rank, lane, slice};
    const ScanClock clock{windows, !fresh};
#pragma unroll 1
    for (unsigned w = 0; w < windows; ++w) {
      if (phases.reads(w)) {
        const auto visit = w - fresh;
        const bool save = kReverse && arena.scan.overlays_mass() && clock.deposit(w);
        if constexpr (R != Role::kDigits) {
          const unsigned bytes =
              kScan ? Shape::kVolume * (2 * Share + sizeof(float)) : Shape::kImageBytes;
          arena.publication.admit(visit, !physical && !rank, lane, bytes);
          if constexpr (kReverse) {
            owner.publish_values(arena, route);
            pullback::Adjoint<Levels, Share, Image> state{args, owner, arena};
            state.template mass<pullback::Action::kPublish>();
            if (save) state.template mass<pullback::Action::kSave>();
          } else
            owner.publish(arena, route);
          arena.publication.image.publish(lane);
        }
        join_workers();
        consume<true, R>(visit & 1);
        join_workers();
        if constexpr (kReverse) {
          if (save) {
            if constexpr (R != Role::kDigits) {
              pullback::Adjoint<Levels, Share, Image> state{args, owner, arena};
              state.template mass<pullback::Action::kRestore>();
            }
            join_workers();
          }
        }
      }
      if constexpr (kScan) {
        if (!clock.deposit(w)) continue;
      }
      if constexpr (R == Role::kExpand) {
        if (!slice) {
          const unsigned used = 32 * route.banks * route.fragment;
          const unsigned padding = ops::warp_uniform(route.panel_bytes - used);
          if (padding) {
            const auto base =
                ops::smem_addr(&arena) + Layout::kOperandBase + 2 * team * route.panel_bytes + used;
            const unsigned local = 16 * (rank * 32 + lane);
#pragma unroll 1
            for (unsigned j = 0; j < padding; j += 16 * 128) {
#pragma unroll 1
              for (unsigned panel = 0; panel < 2; ++panel)
                ops::store_shared_u128_if(base + panel * route.panel_bytes + j + local, {},
                                          j + local < padding);
            }
            ops::async_fence();
          }
        }
      }
      consume<false, R>(0, arena.value_origin + w * Layout::kWindow * args.writers.heads);
      join_workers();
    }
  }
};
}  // namespace fsla::carry::blackwell
