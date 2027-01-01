// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One tensor interval, with packet references local to its record.
#pragma once

#include "common/carry/program.cuh"
#include "plan/carry_plan.h"

namespace fsla::carry {

struct FoldGeometry {
  unsigned fragments, fan_bits, banks = 4;

  __host__ __device__ constexpr unsigned lists_log() const {
    const unsigned bits = unsigned(banks == 2) + 2 * unsigned(banks == 4);
    return fan_bits < bits ? bits - fan_bits : 0;
  }

  __host__ __device__ constexpr unsigned lists() const { return 1u << lists_log(); }

  __host__ __device__ constexpr unsigned list(unsigned destination, unsigned bank) const {
    return (banks * destination + bank) >> fan_bits;
  }

  __host__ __device__ constexpr unsigned destinations() const {
    return (fragments + banks - 1) >> (unsigned(banks == 2) + 2 * unsigned(banks == 4));
  }
};

//: Rank bits select disjoint power-of-two digit fields. Destination bits
//: never overwrite them, so one origin tuple proves alignment for the CTA.
struct FoldSupply {
  unsigned owner, readers;

  __host__ __device__ static constexpr unsigned distinctions(FoldGeometry g, uint4 first,
                                                             bool consecutive) {
    if (g.fragments < g.banks) return 3;
    constexpr unsigned lines = 0xf0f0f0f0u;
    const auto low = unsigned(((first.x ^ first.y) & lines) != 0);
    const auto high = unsigned(((first.x ^ first.z) & lines) != 0);
    const auto panels = low | (high << 1);
    if (consecutive) return panels;
    const auto lists = (g.banks - 1) & ~((1u << g.fan_bits) - 1);
    //: Two-bank gathers partition each list into even and odd rows.
    return panels | lists | (g.banks == 2 ? 2u : 0u);
  }

  __host__ __device__ static constexpr FoldSupply bind(unsigned bits, unsigned team,
                                                       unsigned rank) {
    //: Prefer the two partitions away from the tensor issuers.
    const auto owner = (rank & bits) | ((2u + team) & ~bits);
    return {owner, 4u >> ((bits & 1) + (bits >> 1))};
  }
};

//: Four 13-bit counts packed in halfwords. Full-window sources synthesize their IDs.
//: One 32-column packet page holds 8, 16 or 32 complete rounds of explicit lists.
struct FoldRun {
  unsigned destination, first, rounds;
  unsigned ab, cd;
  unsigned term = 0;

  __host__ __device__ constexpr uint4 encode(unsigned origin) const {
    return {origin, destination | (first << 8) | ((rounds - 1) << 16) | (term << 24), ab, cd};
  }

  __host__ __device__ static constexpr FoldRun decode(uint4 v) {
    return {v.y & 255, (v.y >> 8) & 255, 1 + ((v.y >> 16) & 255), v.z, v.w, v.y >> 24};
  }

  __host__ __device__ constexpr unsigned length(unsigned bank) const {
    return ((bank < 2 ? ab : cd) >> (16 * (bank & 1))) & 65535;
  }
};

//: The producer and worker use the same interleave. A worker need
//: only retain the starting packet and log stride for this phase.
struct FoldPackets {
  unsigned first, shift;

  __host__ __device__ static constexpr FoldPackets of(FoldGeometry geometry, unsigned rank) {
    return {(rank & (geometry.banks - 1)) >> geometry.fan_bits, geometry.lists_log()};
  }

  __host__ __device__ constexpr unsigned packet(unsigned repeat) const {
    return first + (repeat << shift);
  }
};
}  // namespace fsla::carry
