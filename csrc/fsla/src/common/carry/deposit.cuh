// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Identical packet order and two-stage sparse updates for forward and state replay.
#pragma once

#include "common/carry/fold_issue.cuh"
#include "common/carry/fold_values.cuh"
#include "common/carry/expansion.cuh"
#include "common/carry/pages.cuh"
#include "common/carry/scan.cuh"
#include "common/resource/stage.cuh"

namespace fsla::carry {

//: @region fold_run
template <int Levels, unsigned Share, bool Compact = false, class Worker, class Product>
__device__ void deposit(Worker& worker, const Snapshot& item, unsigned row,
                        const PhaseRecord& phase, unsigned selector_offset, Product product_at) {
  using Shape = plan::CarryShapeLayout<Share>;
  constexpr unsigned kBanks = Shape::kBanks, kParts = Shape::kParts;
  auto& arena = worker.arena;
  const auto& args = worker.args;
  const unsigned team = worker.team, rank = worker.rank, slice = worker.slice;
  const auto index = [&] {
    if constexpr (Compact)
      return ops::lane_index();
    else
      return worker.lane;
  };
  const auto lane = index();
  const bool issuer = worker.issuer;
  auto& folded = worker.folded;
  auto& loaded = worker.loaded;
  const auto& route = arena.route;
  const auto origin = item.field(0, 0);
  const auto run = FoldRun::decode({origin, item.field(0, 1), item.field(0, 2), item.field(0, 3)});
  const unsigned rounds = ops::warp_uniform(run.rounds);
  const unsigned n = route.fragment;
  const unsigned span = route.span();
  const unsigned part = rank / kBanks;
  const unsigned bank = phase.control.z;
  const unsigned length = run.length(bank);
  const bool identity = length == plan::CarryBlock::kWindow;
  const auto owner = FoldPartition::of(route.banks, part, identity);
  const auto offset = owner.paired ? 0 : part * span;
  const bool contributes = ops::lane_all(offset < n);
  const unsigned digits = item.field(0, 4 + (owner.paired ? bank : rank));
  const auto& layout = owner.paired ? arena.paired_fold : arena.layouts[0];
  DigitProjection<Levels, 16> projection{};
  projection.use(layout, phase.address.y, digits);
  DigitTransfer<Levels> transfer{};
  transfer.bind(projection, args.writers.maps, identity);
  unsigned maps = 0;
  unsigned x[Levels];
  static_for<Levels>([&](auto i) {
    if constexpr (Compact)
      maps |= (projection.source[i].gather + unsigned(identity) * DigitMaps::kWidths) << (8 * i);
    else
      x[i] = ops::taken_here(projection.source[i].panel.x);
  });
  auto rows = FoldValues::Rows::bind(args.writers, lane, slice * kParts + part, origin, row);
  if (!owner.supplies(lane)) rows.scale = InstructionBatch::kPacket;
  const unsigned coords = phase.address.z;
  const unsigned bar = phase.address.w;
  const auto coord = Compact ? 0u : ops::taken_here(coords + 4 * (rows.scale >> owner.paired));
  const bool writes = ops::taken_here((rows.scale < InstructionBatch::kPacket) & !identity);
  const auto cached = ops::smem_addr(&arena) + selector_offset + ScanControl::rank(team, rank);
  if constexpr (Compact) {
    ops::store_shared_u128_if(cached, {maps, digits, phase.address.y, owner.paired}, issuer);
    ops::store_shared_u128_if(cached + offsetof(RankRecord, shape),
                              {transfer.leading_stride, transfer.group_bytes, coords, bar}, issuer);
    ops::warp_sync();
  }
  const auto start = [&](const FoldValues& v, FoldPacket pkt, unsigned count) {
    const auto field = Compact ? ops::taken_here(coords) + 4 * (rows.scale >> owner.paired) : coord;
    ops::store_shared_u32_if(field, v.coordinate, writes);
    ops::async_fence();
    ops::warp_sync();
    if (contributes && count && issuer) {
      if constexpr (Compact) {
        DigitTransfer<Levels> local;
        const auto plan = ops::load_shared_v4(cached);
        const auto transfer_info = ops::load_shared_v4(cached + offsetof(RankRecord, shape));
        const auto keys = plan.x;
        const auto origin_bytes = plan.y;
        const auto pitch = plan.w ? 8 * 32 : 16 * 32;
        const auto base = plan.z;
        unsigned columns[Levels];
        static_for<Levels>([&](auto i) {
          local.handle[i] = args.writers.maps.slots + ((keys >> (8 * i)) & 31);
          local.raw[i] = base + i * pitch;
          columns[i] = (origin_bytes >> (8 * i)) & 240;
        });
        local.leading_stride = transfer_info.x;
        local.group_bytes = transfer_info.y;
        local.start(columns, count, identity, origin + pkt.first, transfer_info.z, transfer_info.w);
      } else {
        transfer.start(x, count, identity, origin + pkt.first, coords, bar);
      }
    }
    ops::warp_sync();
  };
  const auto initial = Compact ? 0u : ops::taken_here(FoldPacket::consecutive(run.first, lane));
  const auto packet = [&](unsigned turn, unsigned at) {
    const auto count = min(InstructionBatch::kPacket, max(at, length) - at);
    const FoldPackets ids{phase.control.w & 255, phase.control.w >> 8};
    unsigned pair;
    if constexpr (Compact) {
      const auto ordinal = ops::taken_here(at);
      pair = FoldPacket::consecutive(ordinal >> 4, lane);
      if (!identity && count) {
        const auto fields = ops::load_shared_v4(ops::smem_addr(&worker.scratch.fold[rank].control));
        const FoldPackets local{fields.w & 255, fields.w >> 8};
        pair = item.pair(local.packet(turn), index() >> 2, true);
      }
    } else {
      pair = FoldPacket::advance(initial, turn);
      if (!identity && count) pair = item.pair(ids.packet(turn), lane >> 2, true);
    }
    return FoldPacket{pair, at, count};
  };
  unsigned at = run.first * InstructionBatch::kPacket;
  const auto first = packet(0, at);
  auto current = FoldValues::fetch(rows, first, product_at);
  unsigned count = owner.rows(first.count);
  start(current, first, count);

  const auto panel = phase.address.x;
  const auto input = phase.control.x;
  const auto lead = layout.axes[Levels - 1] & 127;
  const auto u = FoldPartition::expand_lane(index(), lead + 1, route.split);
  const auto k = owner.k(u);
  const auto src = ops::taken_here(FoldPacket::owner(k));
  const auto token = ops::taken_here(owner.row(u));
  Expansion<Levels, Share, Compact> expansion{};
  expansion.bind(layout, transfer, digits, token, identity);
  expansion.place(route, lead, k, owner.leaf(u, span, route.split), bank,
                  panel + 64 * (offset + n * (bank / 2)));
  auto mma = FoldIssue<kBanks>::bind(route, run.destination, arena.tensor, input, panel,
                                     ops::smem_addr(&arena) + selector_offset);
  const bool owns_issue = ops::lane_all(rank == team);
  const auto saved = ops::smem_addr(worker.scratch.issue);
  if constexpr (Compact) {
    const bool save = owns_issue && issuer;
    ops::store_shared_u128_if(saved, {mma.base, mma.dest, mma.value, mma.input}, save);
    ops::store_shared_u128_if(saved + 16, {mma.panel, mma.second, mma.mass, mma.selectors}, save);
    ops::store_shared_u128_if(saved + 32, {mma.steps, mma.stride, mma.mass_slot, run.ab}, save);
    ops::store_shared_u32_if(saved + 48, run.cd, save);
    ops::warp_sync();
  }
  const auto ready = ops::taken_here(1 + 2 * team);
  const auto done_base = phase.control.y;
  const auto target = ops::taken_here(input + (rank << 21));
  auto delta = resource::Stages<2>::stage(folded) * route.panel_bytes;
  typename Expansion<Levels, Share, Compact>::Captured captured{};
  FoldPacket next{};
  if (rounds > 1) next = packet(1, at + InstructionBatch::kPacket);
#pragma unroll 1
  for (unsigned i = 0; i < rounds; ++i) {
    const auto key = resource::Stages<2>::stage(folded);
    const auto parity = resource::Stages<2>::parity(folded) ^ 1;
    const auto done = done_base + 8 * key;
    const auto free = ops::mbar_test(done, parity);
    //: Consume the current scale before the refill can reuse its
    //: scoreboard. Keep the transpose independent of the pending LDGs.
    const auto product = ops::lane_broadcast(current.product, src);
    auto transposed = current;
    transposed.transpose();
    if (i + 1 < rounds) current = FoldValues::fetch(rows, next, product_at);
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
    if (contributes) expansion.publish(captured, span, product, delta, span >= 16 || index() < 16);
    ops::async_fence();
    ops::tensor_writes_done();
    if (worker.operands_ready(owns_issue, ready + key, 128)) {
      FoldIssue<kBanks> port;
      FoldRun counts{};
      if constexpr (Compact) {
        const auto a = ops::load_shared_v4(saved);
        const auto b = ops::load_shared_v4(saved + 16);
        const auto c = ops::load_shared_v4(saved + 32);
        port = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z};
        counts.ab = c.w;
        counts.cd = ops::load_shared_u32(saved + 48);
      } else {
        port = mma;
        counts = run;
      }
      port.input += 8 * key;
      port.panel += delta / 16;
      port.second += delta / 16;
      FoldIssue<kBanks>::accumulate(counts, port, at, done, slice, issuer);
    }
    delta ^= route.panel_bytes;
    ++folded;
    at += InstructionBatch::kPacket;
  }
}

}  // namespace fsla::carry
