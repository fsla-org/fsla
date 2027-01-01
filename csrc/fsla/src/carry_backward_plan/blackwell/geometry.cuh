// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Reverse deposits visit all read terms. The contraction has one writer list.
#pragma once

#include "carry_backward_plan/blackwell/launch.cuh"
#include "carry_plan/blackwell/geometry.cuh"

namespace fsla::carry_backward_plan::blackwell {

using carry_plan::blackwell::Local;
using carry_plan::blackwell::Placement;
using carry_plan::blackwell::Reuse;
using carry_plan::blackwell::kRemoteFoldBits;
using carry_plan::blackwell::kRemoteReadBits;
using carry::planning::Shape;
using carry::planning::Probability;
using carry::planning::exponent;
using carry::planning::kPrefixes;
using carry::planning::kSeedBits;

//: A continuous partial-packet allowance capped at one group per hit.
template <int Width>
__device__ __forceinline__ float groups(float hits) {
  return fminf(hits, (hits + (Width - 1)) / Width);
}

struct Pressure {
  float issue, traffic;

  __device__ __forceinline__ float cost(float deposit) const {
    return fmaxf((deposit + issue) * 0.5f, traffic);
  }
};

//: Relative work prices for the signed selector, contraction and gradients.
//: These are planning weights, independent of operand values and benchmark names.
template <int Depth, int Share>
struct Price {
  const Probability& table;
  unsigned base;
  float rows;
  int volume;

  __device__ __forceinline__ float deposit(Shape tile, int bits, int terms) const {
    float total = 0, packets = 0;
    constexpr int kStep = plan::CarryBlock::kPacket;
#pragma unroll 1
    for (int g = 0; g < terms; ++g) {
      const float hits = rows * table.visits<Depth>(g * plan::kCarryMaxLevels, tile, base);
      total += hits;
      packets += groups<kStep>(hits);
    }
    const int n = min(1 << bits, 2 * Share);
    const int banks = min(int(plan::CarryShapeLayout<Share>::kBanks), volume >> ops::last_set(n));
    const float rounds =
        packets * (volume >> ops::last_set(n)) * __int_as_float((127 - ops::last_set(banks)) << 23);
    return rounds * (4 * (214 + 12 * Depth) + n) + 1.9f * total * (volume >> bits);
  }

  __device__ __forceinline__ Pressure contract(Shape tile, int bits, int second,
                                               bool masked) const {
    const float hits = rows * table.visits<Depth>(Probability::kWriter, tile, base);
    const int lists = volume >> bits;
    const float stripes = groups<128>(hits) * lists;
    const float ranks = groups<32>(hits) * lists;
    const int hbits = Depth > 1 ? min(kSeedBits, exponent(tile, second)) : 0;
    const int height = 1 << hbits;
    const int parts = 1 << (bits - kSeedBits - hbits);
    const int digits = 16 + (Depth > 1 ? height + Depth - 2 : 0);
    const float rectangles = ranks * parts;
    const int per = 71 + 28 * Depth + height * (96 + 2 * Depth) + digits;
    const float active = hits * lists;
    const float issue = rectangles * per + stripes * (132 * (1 << (bits - kSeedBits)) + 204)
                        + ranks * 191 + 1.9f * active;
    const float drain = active * ((10.16f / 32) * parts * digits + (6.32f / 32) * Share);
    const float gather = masked ? rectangles * (32 * Depth * 16 * 0.48f) : 0;
    return {issue, fmaxf(drain, gather)};
  }
};

//: Local contractions test the deposit costs in the first octave. Each
//: distributed group uses only the lanes for its legal deposit prefix sizes.
template <int Depth, int Share>
__device__ __forceinline__ Placement descending(const Arguments& args, int lane,
                                                const Probability& table, const Local& local) {
  using Storage = plan::CarryShapeLayout<Share>;
  const auto& source = args.source;
  const auto fold = local.read;
  const auto read = local.fold;
  constexpr int kRemotePrefixes = kRemoteFoldBits - kSeedBits + 1;
  constexpr int kCuts = (ops::kBallotLanes - kPrefixes) / kRemotePrefixes;
  static_assert(plan::CarryBlock::kMaxCluster <= 1u << kCuts);
  const auto remote_lane = static_cast<unsigned>(lane) - kPrefixes;
  const int cut = lane < kPrefixes ? 0 : 1 + int(remote_lane / kRemotePrefixes);
  const int size = kSeedBits + (cut ? int(remote_lane % kRemotePrefixes) : lane);
  const int fb = min(size, local.target);
  const int remote_bits = int(Storage::kVolumeBits) + cut - size;
  const int rb = cut ? min(kRemoteReadBits, max(kSeedBits, remote_bits)) : fb;
  bool allowed = cut == 0
                 || ((1u << cut) <= args.capacity && remote_bits == rb
                     && local.target == int(Storage::kVolumeBits));
  Shape topology = 0;
  bool masked = false;
  static_for<Depth>([&](auto i) {
    topology |= Shape(ops::last_set(source.widths[i])) << (8 * i);
    masked |= source.masks[source.read_terms][i].words != nullptr;
  });

  const auto box = cut ? topology : local.box;
  const Shape ft = fold.prefix<Depth>(box, fb);
  const Shape rt = read.prefix<Depth>(box, rb);
  static_for<Depth>([&](auto i) { allowed &= !cut || !exponent(ft, i) || !exponent(rt, i); });
  const int volume = 1 << local.target;
  const Price<Depth, Share> price{table, ops::taken_here(ops::smem_addr(&table)), args.mean_rows,
                                  volume};
  const float rounds = price.deposit(ft, fb, source.read_terms);
  const auto pressure = price.contract(rt, rb, read.level(1), masked);
  float cheapest = pressure.cost(ops::lane_broadcast(rounds, 0));
  int which = 0;
  constexpr int kSteps = Storage::kVolumeBits - kSeedBits;
  static_for<kSteps>([&](auto i) {
    const float cost = pressure.cost(ops::lane_broadcast(rounds, i + 1));
    if (cost < cheapest) which = i + 1;
    cheapest = fminf(cheapest, cost);
  });
  const float remote = volume * ((2 * Share + 4) / 32.0f) * (1 - __int_as_float((127 - cut) << 23));
  const float score = cut ? pressure.cost(rounds) + remote : cheapest;

  const int priority = allowed ? -__float_as_int(score) : INT_MIN;
  const int best = ops::lane_max(priority);
  const int key = cut ? lane + kPrefixes * kPrefixes : which * kPrefixes + lane;
  const int tie = priority == best ? -key : INT_MIN;
  const int winning = ops::lane_max(tie);
  const int chosen = ops::lowest_set_raw(ops::lane_ballot(tie == winning));
  const int shift = ops::lane_broadcast(cut, chosen);
  const int pick = ops::lane_broadcast(which, chosen);
  const auto x = ops::lane_broadcast(ft, shift ? chosen : pick);
  const auto y = ops::lane_broadcast(rt, chosen);
  const int bits = ops::lane_broadcast(size, chosen);
  const auto own_f =
      shift ? x | read.prefix<Depth>(y, int(Storage::kVolumeBits) - bits) : local.box;
  const auto own_r = shift ? y | fold.prefix<Depth>(x, bits - shift) : local.box;
  return {fold, read, own_f, own_r, x, y, 1u << shift, unsigned(volume)};
}

template <int Depth, int Share, int Window, class Bt>
__device__ __forceinline__ void select_geometry(const Arguments& args, unsigned writer, int lane) {
  using Tiles = SmemLayout<Bt, 1, One<carry::planning::ProbabilityTile, Probability>>;
  Probability& table = *Tiles::template get<carry::planning::ProbabilityTile>();
  const auto& source = args.source;
  const Reuse policy = args.reverse ? Reuse{4 * (Share + 1), 2 * Share}
                                    : Reuse{2 * source.channels, 4 * (source.channels + 1)};
  const auto local = carry_plan::blackwell::grow<Depth, Share>(source, writer, lane, table, policy);
  auto pick = args.reverse ? descending<Depth, Share>(args, lane, table, local)
                           : carry_plan::blackwell::forward<Depth, Share, Window>(
                                 source, lane, table, policy, local);
  //: Ascending deposits must match forward even if the scan admits a smaller group.
  if (pick.group > args.capacity) {
    pick.read_box = pick.box;
    pick.read = pick.fold;
    pick.rt = pick.ft;
    pick.group = 1;
  }
  const auto f = ops::warp_uniform(ops::prmt(pick.ft, 0, pick.fold.forward));
  const auto r = ops::warp_uniform(ops::prmt(pick.rt, 0, pick.read.forward));
  ops::warp_sync();
  if (!lane) {
    auto& record = args.records[writer];
    pick.template publish<Depth>(record.geometry);
    auto route = plan::deposit_route<Depth, Share>(pick.volume, f, r);
    const unsigned height = Depth > 1 ? 1u << min(kSeedBits, exponent(r, 1)) : 1u;
    route.band = plan::CarryBlock::kPacket * height;
    route.read_pitch = plan::CarryBlock::kReadRows * 32 * Depth;
    const auto scan = plan::scan_layout<Share>(
        route, args.logical, source.read_terms, args.reverse, pick.read.level(0),
        Depth > 1 ? pick.read.level(1) : Depth, 1u << exponent(r, 0), height);
    route.end = scan.shared_end;
    record.geometry.route = route;
    record.scan = scan;
  }
}

}  // namespace fsla::carry_backward_plan::blackwell
