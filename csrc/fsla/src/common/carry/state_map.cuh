// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Map fold slots to stored leaves, publication ranks and mass cells.
#pragma once

#include "common/static_for.cuh"
#include "common/atoms/warp.cuh"
#include "plan/carry_plan.h"

namespace fsla::carry {

struct StateMap {
  unsigned fold_shift, read_shift, mask, read_mask;
  unsigned source_shift, peer_shift, extent, read_extent;

  template <int Levels, class Log>
  __host__ __device__ static StateMap of(const plan::CarryPlan& p, Log log) {
    StateMap out{};
    unsigned a = 0, b = 0, u = 0, v = 0;
    static_for<Levels>([&](auto i) {
      const unsigned x = p.fold.order[i], y = p.read.order[i], k = 8 * i;
      out.fold_shift |= a << (8 * x);
      out.read_shift |= b << (8 * y);
      out.mask |= unsigned(p.fold_box[i] - 1) << k;
      out.read_mask |= unsigned(p.read_box[i] - 1) << k;
      a += log(p.fold_box[x]);
      b += log(p.read_box[y]);
      const unsigned wb = log(p.fold_box[i]), rb = log(p.read_box[i]), total = log(p.enclosing(i));
      out.extent |= wb << k;
      out.read_extent |= rb << k;
      out.source_shift |= u << k;
      out.peer_shift |= v << k;
      u += total - wb;
      v += total - rb;
    });
    return out;
  }

  //: Low coordinate bits index a private box. Higher bits in the enclosing
  //: box supply the source or destination rank, in physical level order.
  struct Target {
    unsigned peer, leaf;
  };

  template <int Levels>
  __host__ __device__ Target target(unsigned x, unsigned rank) const {
    Target out{};
    static_for<Levels>([&](auto i) {
      const auto field = [&](unsigned packed) { return (packed >> (8 * i)) & 255; };
      const auto f = field(mask), r = field(read_mask);
      const auto local = (x >> field(fold_shift)) & f;
      const auto high = ((rank >> field(source_shift)) << field(extent)) & r;
      out.leaf |= ((local | high) & r) << field(read_shift);
      out.peer |= (local >> field(read_extent)) << field(peer_shift);
    });
    return out;
  }

  template <int Levels>
  __host__ __device__ unsigned permute(unsigned x, unsigned target) const {
    unsigned result = 0;
    static_for<Levels>([&](auto i) {
      const unsigned off = 8 * i;
      const auto digit = (x >> ((fold_shift >> off) & 255)) & ((mask >> off) & 255);
      result |= digit << ((target >> off) & 255);
    });
    return result;
  }

  __host__ __device__ static constexpr unsigned channel(unsigned lane) {
    return 8 * ((lane >> 1) & 3) + 2 * (lane >> 3) + (lane & 1);
  }
};

//: The selector MMA scatters the banks over rows and columns. The second partial
//: lives eight rows away on narrow fragments and four columns away on wide ones.
struct MassCell {
  unsigned leaf;
  bool owner;

  __host__ __device__ static constexpr unsigned selector(unsigned step) {
    return step / 2 + 2 * (step % 2);
  }

  __host__ __device__ static constexpr MassCell at(unsigned n, unsigned team, unsigned rank,
                                                   unsigned lane, unsigned col,
                                                   unsigned banks = 4) {
    const unsigned row = 32 * rank + lane;
    const unsigned k = n == 16   ? (lane & 7) + 8 * (rank & 1)
                       : n == 32 ? (lane & 7) + 8 * ((row % 64) / 16)
                                 : row % 64;
    const unsigned bank = banks * (team + 4 * (col / 2)) + 2 * (rank / 2) + col % 2;
    const bool keep = n == 16 ? lane < 8 : n == 32 ? !(lane & 8) : true;
    return n == plan::CarryBlock::kMaxFragment
               ? MassCell{(banks * team + col) * n + row, col < banks}
               : MassCell{bank * n + k, keep && rank < banks};
  }
};

struct MassLane {
  unsigned owner, slot;

  __host__ __device__ constexpr float select(float a, float b, float c, float d) const {
    return slot >= 2 ? (slot == 3 ? d : c) : (slot == 1 ? b : a);
  }

  __host__ __device__ static constexpr MassLane at(unsigned n, unsigned lane) {
    return {n == 16   ? lane & 7
            : n == 32 ? (lane & 7) + 2 * (lane & 8)
                      : lane,
            n == 16   ? lane >> 3
            : n == 32 ? lane >> 4
                      : 0u};
  }
};

//: Four publishers keep disjoint source columns even if only two
//: workers update them. An N128 interval is copied in two equal ranges.
struct PublicationRange {
  unsigned first, offset, count;

  __host__ __device__ static constexpr PublicationRange of(unsigned n, unsigned team) {
    const bool split = n == plan::CarryBlock::kMaxFragment;
    return {split ? team % 2 : team, split ? (team / 2) * (n / 2) : 0, split ? n / 2 : n};
  }
};

}  // namespace fsla::carry
