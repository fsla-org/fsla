// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One warp scores all legal prefixes across the possible box doublings (docs/guides/blackwell/carry.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "carry_plan/blackwell/launch.cuh"
#include "common/carry/geometry.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"
#include "common/smem_layout.cuh"
#include "common/static_for.cuh"

namespace fsla::carry_plan::blackwell {

using carry::planning::AccessOrder;
using carry::planning::Candidates;
using carry::planning::Probability;
using carry::planning::ProbabilityTile;
using carry::planning::Shape;
using carry::planning::Work;
using carry::planning::exponent;
using carry::planning::kLaneTerms;
using carry::planning::kPrefixes;
using carry::planning::kSeedBits;
using carry::planning::kWarpTerms;
using carry::planning::rank_levels;

//: FIXED bounds on the distributed fold and read prefixes.
inline constexpr int kRemoteFoldBits = 7;
//: FIXED by the 256-digit limit on the read prefix.
inline constexpr int kRemoteReadBits = 8;

struct Reuse {
  //: FIXED by the reuse policy. Equal gains share a bucket for four doublings.
  static constexpr int kGrowthBucketBits = 4;

  int writer, read;

  //: Each visit needs at least one aligned digit line per level. Reverse
  //: deposits read terms and contracts the writer, exchanging the two prices.
  template <int Depth>
  __device__ static constexpr Reuse for_channels(int channels, bool reverse = false) {
    constexpr int digits = Depth * plan::CarryLayout::kUnit;
    const int deposit = 2 * channels + digits;
    const int contract = 4 * (channels + 1) + digits;
    return reverse ? Reuse{contract, deposit} : Reuse{deposit, contract};
  }

  __device__ __forceinline__ float score(float visits, int volume, int cost) const {
    return visits * (cost + 2 * volume);
  }

  __device__ __forceinline__ float gain(const Work& prev, const Work& next) const {
    return writer * fmaxf(0.0f, prev.fold.visits - next.fold.visits)
           + read * fmaxf(0.0f, prev.read.visits - next.read.visits);
  }
};

struct Local {
  AccessOrder fold, read;
  Shape box;
  Work best;
  int target;
};

struct Placement {
  AccessOrder fold, read;
  Shape box, read_box, ft, rt;
  unsigned group, volume;

  template <int Depth>
  __device__ __forceinline__ void publish(plan::CarryPlan& out) const {
    static_for<Depth>([&](auto i) {
      out.fold_box[i] = 1 << exponent(box, i);
      out.read_box[i] = 1 << exponent(read_box, i);
      out.fold.order[i] = fold.level(i);
      out.read.order[i] = read.level(i);
      out.fold.extent[i] = 1 << exponent(ft, i);
      out.read.extent[i] = 1 << exponent(rt, i);
    });
    out.group = group;
  }
};

template <int Depth, int Share, class Policy>
__device__ __forceinline__ Local grow(const Arguments& args, unsigned index, int lane,
                                      Probability& table, Policy policy) {
  using Storage = plan::CarryShapeLayout<Share>;
  constexpr int kLevels = plan::kCarryMaxLevels;

  const int level = lane % kLevels;
  const int read_terms = args.read_terms;
  const unsigned stride = (static_cast<unsigned>(read_terms) + 1) * Depth;
  const auto* density = args.density + std::uint64_t{index} * stride;
  const bool writer = lane < Depth;
  const auto term = [&](int i) { return lane / kLevels + i * kWarpTerms; };
  const auto live = [&](int row) { return row < read_terms && level < Depth; };
  int read_byte[kLaneTerms];
  static_for<kLaneTerms>([&](auto i) {
    const int row = term(i);
    read_byte[i] = live(row) ? density[row * Depth + level] : 0;
  });
  const int write_byte = writer ? density[read_terms * Depth + level] : 0;
  int sum = 0;
  static_for<kLaneTerms>([&](auto i) {
    const int row = term(i);
    const int r = live(row) ? (args.masks[row][level].words ? read_byte[i] + 1 : 256) : 0;
    if (live(row)) table.fill(row * kLevels + level, r);
    sum += r;
  });
  const int w = args.masks[read_terms][level].words ? write_byte + 1 : 256;
  if (writer) table.fill(Probability::kWriter + level, w);
  constexpr int kLanes = ops::kBallotLanes;
#pragma unroll
  for (int step = kLevels; step < kLanes; step *= 2) sum += ops::lane_xor(sum, step);

  const int axis = lane / kPrefixes;
  const int storage = args.order[level % Depth];
  const AccessOrder fold = rank_levels<Depth>(w, storage, lane);
  const AccessOrder read = rank_levels<Depth>(sum, storage, lane);
  const auto base_address = ops::taken_here(ops::smem_addr(&table));
  const Candidates<Depth, Policy> choices{table,  base_address, fold, read,
                                          policy, read_terms,   lane};

  Shape box = (kSeedBits << (8 * fold.level(0))) | (kSeedBits << (8 * read.level(0)));
  const int grow = args.order[axis % Depth];
  const int limit = ops::last_set(args.widths[grow]);
  const int total = ops::lane_sum(writer ? ops::last_set(args.widths[level]) : 0);
  const int target = min(total, int(Storage::kVolumeBits));
  int bits = fold.level(0) == read.level(0) ? kSeedBits : 2 * kSeedBits;
  ops::warp_sync();
  auto best = choices.evaluate(box, min(bits, target));
#pragma unroll 1
  for (; ops::lane_any(bits < target); ++bits) {
    const int extent_bits = exponent(box, grow);
    const bool legal = axis < Depth && extent_bits < limit;
    const Shape next = box + (static_cast<Shape>(legal) << (8 * grow));
    const auto candidate = choices.evaluate(next, min(bits + 1, target));
    //: A gain is nonnegative, so an axis at its limit takes -1 with no branch in the loop.
    const int gain = __float_as_int(policy.gain(best, candidate)) | (static_cast<int>(legal) - 1);
    const int most = ops::lane_max(gain);
    //: A tied axis in a smaller bucket wins. Zero excludes every lesser gain.
    static_assert(Policy::kGrowthBucketBits > 0);
    const int bucket = extent_bits / Policy::kGrowthBucketBits;
    const int priority = gain == most ? Probability::kPowers - bucket : 0;
    const int highest = ops::lane_max(priority);
    const int winner = ops::lowest_set_raw(ops::lane_ballot(priority == highest));
    box = ops::lane_broadcast(next, winner);
    best = {candidate.fold.from(winner), candidate.read.from(winner)};
  }

  return {fold, read, box, best, target};
}

template <int Depth, int Share, int Window>
__device__ __forceinline__ Placement forward(const Arguments& args, int lane,
                                             const Probability& table, Reuse policy, Local local) {
  using Storage = plan::CarryShapeLayout<Share>;
  constexpr int kLevels = plan::kCarryMaxLevels;
  const int read_terms = args.read_terms;
  const auto base_address = ops::taken_here(ops::smem_addr(&table));
  auto [fold, read, box, best, target] = local;

  //: One lane per pair of disjoint topology prefixes. Their union covers an
  //: aligned group and each side retains the low digits of the other prefix.
  Shape read_box = box;
  unsigned group = 1;
  static_assert(plan::CarryBlock::kMaxCluster <= 1u << (ops::kBallotLanes / kPrefixes));
  if (ops::lane_all(args.cluster > 1)) {
    const unsigned log_group = 1 + lane / kPrefixes;
    const unsigned fb = kSeedBits + lane % kPrefixes;
    const unsigned rb = Storage::kVolumeBits + log_group - min(fb, unsigned(kRemoteFoldBits));
    Shape topology = 0;
    int old_f = 0, old_r = 0;
    static_for<Depth>([&](auto i) {
      topology |= Shape(ops::last_set(args.widths[i])) << (8 * i);
      old_f += exponent(best.fold.tile, i);
      old_r += exponent(best.read.tile, i);
    });
    const Shape ft = fold.prefix<Depth>(topology, fb);
    const Shape rt = read.prefix<Depth>(topology, rb);
    bool legal = (1u << log_group) <= args.cluster && fb <= kRemoteFoldBits && rb >= kSeedBits
                 && rb <= kRemoteReadBits;
    static_for<Depth>([&](auto i) { legal &= !exponent(ft, i) || !exponent(rt, i); });
    const float fv = table.visits<Depth>(Probability::kWriter, ft, base_address)
                     * __uint_as_float((127 - fb) << 23);
    float rv = table.visits<Depth>(0, rt, base_address);
#pragma unroll 1
    for (int j = 1; j < read_terms; ++j) rv += table.visits<Depth>(j * kLevels, rt, base_address);
    rv *= __uint_as_float((127 - rb) << 23);
    const auto score = [&](float v, int bits, int cost) {
      return policy.score(v, 1 << bits, cost);
    };
    const float local =
        score(best.fold.visits, old_f, policy.writer) + score(best.read.visits, old_r, policy.read);
    const float remote = (Storage::kImageBytes / float(Storage::kVolume * Window))
                         * (1.0f - __uint_as_float((127 - log_group) << 23));
    const float cost = score(fv, fb, policy.writer) + score(rv, rb, policy.read) + remote;
    const int gain = legal && cost < local ? __float_as_int(local - cost) : 0;
    const int most = ops::lane_max(gain);
    const int chosen = ops::lowest_set_raw(ops::lane_ballot(gain == most));
    const Shape x = ops::lane_broadcast(ft, chosen);
    const Shape y = ops::lane_broadcast(rt, chosen);
    const int cut = 1 + chosen / kPrefixes;
    const auto own_f =
        x | read.prefix<Depth>(y, int(Storage::kVolumeBits) - (kSeedBits + chosen % kPrefixes));
    const auto own_r = y | fold.prefix<Depth>(x, kSeedBits + chosen % kPrefixes - cut);
    if (most) {
      box = own_f;
      read_box = own_r;
      best.fold.tile = x;
      best.read.tile = y;
      group = 1u << cut;
    }
  }
  return {fold, read, box, read_box, best.fold.tile, best.read.tile, group, 1u << target};
}

template <int Depth, int Share, int Window, class Bt>
__device__ __forceinline__ void select_geometry(const Arguments& args, unsigned index, int lane) {
  using Tiles = SmemLayout<Bt, 1, One<ProbabilityTile, Probability>>;
  Probability& table = *Tiles::template get<ProbabilityTile>();
  const auto policy = Reuse::for_channels<Depth>(args.channels);
  const auto local = grow<Depth, Share>(args, index, lane, table, policy);
  const auto pick = forward<Depth, Share, Window>(args, lane, table, policy, local);
  const auto fold_axes = ops::warp_uniform(ops::prmt(pick.ft, 0, pick.fold.forward));
  const auto read_axes = ops::warp_uniform(ops::prmt(pick.rt, 0, pick.read.forward));
  //: Retire all probability reads before another writer reuses the table.
  ops::warp_sync();
  if (lane == 0) {
    static_assert(Bt::kTraits.caps.smem_per_cta_optin >= plan::CarryBlock::kRequiredBytes);
    auto& out = args.records[index];
    pick.template publish<Depth>(out);
    out.route = plan::carry_route<Depth, Share>(pick.volume, fold_axes, read_axes);
  }
}

}  // namespace fsla::carry_plan::blackwell
