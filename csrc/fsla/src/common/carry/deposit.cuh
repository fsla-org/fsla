// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Identical packet order and two-stage sparse updates for forward and state replay.
#pragma once

#include "common/carry/fold_issue.cuh"
#include "common/carry/fold_values.cuh"
#include "common/carry/expansion.cuh"
#include "common/carry/pages.cuh"
#include "common/carry/scan.cuh"
#include "common/carry/adjoint.cuh"
#include "common/resource/stage.cuh"

namespace fsla::carry {

//: @region fold_run
template <int Levels, unsigned Share, bool Compact = false, bool Reverse = false, class Worker,
          class Product>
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
  const auto writer = item.field(0, 0);
  const auto run = FoldRun::decode({writer, item.field(0, 1), item.field(0, 2), item.field(0, 3)});
  const unsigned origin =
      Reverse ? writer
                    + (ops::load_shared_u32(ops::smem_addr(&arena.traversal[0].writer))
                           * (args.terms - 1)
                       + run.term)
                          * args.tokens
              : writer;
  const unsigned rounds = ops::warp_uniform(run.rounds);
  const unsigned n = route.fragment;
  const unsigned span = route.span();
  const unsigned part = rank / kBanks;
  const unsigned bank = phase.control.z & 255;
  const unsigned capacity = Compact ? 1u : ops::warp_uniform(phase.control.z >> 8);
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
  unsigned x[Levels];
  static_for<Levels>([&](auto i) { x[i] = ops::taken_here(projection.source[i].panel.x); });
  auto rows = FoldValues::Rows::bind(args.writers, lane, slice * kParts + part, origin,
                                     Reverse ? writer : row);
  if (!owner.supplies(lane)) rows.scale = InstructionBatch::kPacket;
  const unsigned coords = phase.address.z;
  const unsigned bar = phase.address.w;
  const auto coord = Compact ? 0u : ops::taken_here(coords + 4 * (rows.scale >> owner.paired));
  const bool writes = ops::taken_here((rows.scale < InstructionBatch::kPacket) & !identity);
  using Landing = resource::Stages<Compact ? 1 : 2>;
  const auto pitch = Compact ? 0u : route.fold_pitch / plan::CarryBlock::kStreamWarps;
  const auto start = [&](const FoldValues& v, FoldPacket pkt, unsigned count, unsigned visit) {
    const auto field = Compact ? ops::taken_here(coords) + 4 * (rows.scale >> owner.paired) : coord;
    ops::store_shared_u32_if(field, v.coordinate, writes);
    ops::async_fence();
    ops::warp_sync();
    if (contributes && count && issuer) {
      const auto slot = Landing::stage(visit);
      transfer.start(x, count, identity, origin + pkt.first, coords, bar + 8 * slot, pitch * slot);
    }
    ops::warp_sync();
  };
  const auto lists = Compact ? ops::taken_here(phase.control.w) : phase.control.w;
  const auto initial = Compact ? 0u : ops::taken_here(FoldPacket::consecutive(run.first, lane));
  const auto packet = [&](unsigned turn, unsigned at) {
    const auto count = min(InstructionBatch::kPacket, max(at, length) - at);
    auto pair = Compact ? FoldPacket::consecutive(ops::taken_here(at) >> 4, lane)
                        : FoldPacket::advance(initial, turn);
    if (!identity && count) {
      const auto packed = Compact ? ops::taken_here(lists) : lists;
      const FoldPackets ids{packed & 255, packed >> 8};
      pair = item.pair(ids.packet(turn), index() >> 2, true);
    }
    return FoldPacket{pair, at, count};
  };
  unsigned at = run.first * InstructionBatch::kPacket;
  const auto first = packet(0, at);
  const auto fetch = [&](FoldPacket values) {
    if constexpr (Reverse)
      return FoldValues::seeds(rows, values, product_at, args.dn, slice * kParts + part);
    else
      return FoldValues::fetch(rows, values, product_at);
  };
  const auto select = [&](FoldPacket values) {
    if constexpr (Reverse) {
      if (!slice) return pullback::SignedSelector::capture(args.dd, writer, rank, kBanks, values);
    }
    return 0u;
  };
  auto mass = select(first);
  auto current = fetch(first);
  unsigned count = owner.rows(first.count);
  start(current, first, count, loaded);

  const auto panel = phase.address.x;
  const auto input = phase.control.x;
  const auto lead = layout.axes[Levels - 1] & 127;
  const auto u = FoldPartition::expand_lane(index(), lead + 1, route.split);
  const auto k = owner.k(u);
  const auto src = ops::taken_here(FoldPacket::owner(k));
  const auto token = ops::taken_here(owner.row(u));
  const auto mapping = Reverse ? ops::taken_here(token | (src << 8)) : 0u;
  Expansion<Levels, Share, Compact> expansion{};
  expansion.bind(layout, transfer, digits, token, identity);
  expansion.place(route, lead, k, owner.leaf(u, span, route.split), bank,
                  panel + 64 * (offset + n * (bank / 2)));
  auto mma = FoldIssue<kBanks>::bind(route, run.destination, arena.tensor, input, panel,
                                     ops::smem_addr(&arena) + selector_offset);
  if constexpr (Reverse) {
    mma.selectors = ops::MatrixDescriptor::local_line(ops::smem_addr(&arena) + arena.scan.selectors
                                                      + team * pullback::SignedSelector::kTeam);
    mma.mass_slot = arena.scan.mass + 8 * run.destination;
  }
  const bool owns_issue = ops::lane_all(rank == team);
  const auto saved = ops::smem_addr(worker.scratch.issue);
  if constexpr (Compact) {
    const bool save = owns_issue && issuer;
    ops::store_shared_u128_if(saved, {mma.base, mma.dest, mma.value, mma.input}, save);
    ops::store_shared_u128_if(saved + 16, {mma.panel, mma.second, mma.mass, mma.selectors}, save);
    //: Only the issuer needs the four bank counts after setup. The page
    //: remains immutable through the run.
    const auto counts = Reverse
                            ? ops::load_shared_u64_if(item.payload - sizeof(InstructionBatch)
                                                          + offsetof(InstructionBatch, work) + 8,
                                                      save)
                            : make_uint2(run.ab, run.cd);
    ops::store_shared_u128_if(saved + 32, {mma.steps, mma.stride, mma.mass_slot, counts.x}, save);
    ops::store_shared_u32_if(saved + 48, counts.y, save);
    ops::warp_sync();
  }
  const auto ready = ops::taken_here(1 + 2 * team);
  const auto done_base = phase.control.y;
  const auto target = ops::taken_here(input + (rank << 21));
  const unsigned panel_bytes = ops::taken_here(route.panel_bytes);
  unsigned pos = 0;
  typename Expansion<Levels, Share, Compact>::Captured captured{};
  FoldPacket next{};
  if (rounds > 1) next = packet(1, at + InstructionBatch::kPacket);
#pragma unroll 1
  for (unsigned i = 0; i < rounds; ++i) {
    const auto key = resource::Stages<2>::stage(folded);
    const auto parity = resource::Stages<2>::parity(folded) ^ 1;
    const auto done = done_base + 8 * key;
    const auto free = ops::mbar_test(done, parity, !pos, true);
    const auto first_slot = key * capacity;
    const auto slot_index = first_slot + pos;
    const unsigned delta = slot_index * panel_bytes;
    //: Consume the current scale before the refill can reuse its
    //: scoreboard. Keep the transpose independent of the pending LDGs.
    const auto owner_lane = Reverse ? ops::taken_here(mapping) >> 8 : src;
    const auto product = ops::lane_broadcast(current.product, owner_lane);
    auto transposed = current;
    if constexpr (!Compact) {
      if (i + 1 < rounds) current = fetch(next);
    }
    transposed.transpose();
    //: A reverse refill widens two vectors per token. Retire the previous
    //: value operand before admitting that wider register batch.
    if constexpr (Reverse) {
      ops::mbar_wait_asked(free, done, parity);
      ops::after_tensor_handoff();
      transposed.publish({target + 8 * slot_index});
    }
    const auto signed_pair = mass;
    const auto incoming = owner.rows(next.count);
    if (i + 1 < rounds) {
      if constexpr (Compact) {
        mass = select(next);
        current = fetch(next);
      } else {
        //: Launch the next packet before taking the current one. Empty
        //: packets leave both the landing and its generation unchanged.
        start(current, next, incoming, loaded + unsigned(count != 0));
      }
    }
    if (contributes) {
      const auto slot = Landing::stage(loaded);
      if (count) {
        ops::mbar_wait_suspended(bar + 8 * slot, Landing::parity(loaded));
        if constexpr (Compact)
          loaded ^= 1;
        else
          ++loaded;
      }
      expansion.capture(captured, (Reverse ? (ops::taken_here(mapping) & 255) : token) < count,
                        pitch * slot);
    }
    if (i + 1 < rounds) {
      count = incoming;
      if constexpr (Compact) start(current, next, count, loaded);
      if (i + 2 < rounds) next = packet(i + 2, at + 2 * InstructionBatch::kPacket);
    }
    if constexpr (!Reverse) {
      ops::mbar_wait_asked(free, done, parity);
      ops::after_tensor_handoff();
      transposed.publish({target + 8 * slot_index});
    }
    if constexpr (Reverse) {
      if (!slice)
        pullback::SignedSelector::publish(ops::smem_addr(&arena) + arena.scan.selectors
                                              + pullback::SignedSelector::kTeam * team
                                              + pullback::SignedSelector::kStage * key,
                                          rank, n, signed_pair);
    }
    if (contributes) expansion.publish(captured, span, product, delta, span >= 16 || index() < 16);
    if (pos + 1 == capacity || i + 1 == rounds) {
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
        port.input += 8 * first_slot;
        port.panel += (first_slot * panel_bytes) / 16;
        port.second += (first_slot * panel_bytes) / 16;
        if constexpr (Reverse) port.selectors += key * (pullback::SignedSelector::kStage / 16);
        auto first_token = at - pos * InstructionBatch::kPacket;
#pragma unroll 1
        for (unsigned j = 0; j <= pos; ++j) {
          FoldIssue<kBanks>::template accumulate<Reverse>(counts, port, first_token, slice, issuer);
          port.input += 8;
          port.panel += panel_bytes / 16;
          port.second += panel_bytes / 16;
          first_token += InstructionBatch::kPacket;
        }
        ops::commit_tensor(done, issuer);
      }
      pos = 0;
      ++folded;
    } else {
      ++pos;
    }
    at += InstructionBatch::kPacket;
  }
}

}  // namespace fsla::carry
