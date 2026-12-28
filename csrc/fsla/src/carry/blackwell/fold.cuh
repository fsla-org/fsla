// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One four-bank interval, with packet references local to its record.
#pragma once

#include "carry/blackwell/program.cuh"

namespace fsla::carry::blackwell {

struct FoldGeometry {
  unsigned fragments, fan_bits;

  __host__ __device__ constexpr unsigned lists_log() const {
    return fan_bits < 2 ? 2 - fan_bits : 0;
  }

  __host__ __device__ constexpr unsigned lists() const { return 1u << lists_log(); }

  __host__ __device__ constexpr unsigned list(unsigned destination, unsigned bank) const {
    return (4 * destination + bank) >> fan_bits;
  }

  __host__ __device__ constexpr unsigned destinations() const { return (fragments + 3) / 4; }
};

//: Subgroups share an instruction and prepare interleaved whole packets.
//: Counts are local to one record, including an odd final primary packet.
struct FoldTurns {
  unsigned groups, first;

  __host__ __device__ constexpr unsigned count(unsigned rounds) const {
    return (rounds + groups - 1 - first) >> (groups - 1);
  }

  __host__ __device__ constexpr unsigned ordinal(unsigned turn) const {
    return turn * groups + first;
  }

  //: One local word per lane covers four packets, spaced by the subgroup count.
  __host__ __device__ constexpr unsigned shift(unsigned fan_bits) const {
    return (fan_bits < 2 ? 2 - fan_bits : 0) + groups - 1;
  }
};

//: Four 13-bit counts packed in halfwords. Full-window sources synthesize their IDs.
//: One 32-column packet page holds 8, 16 or 32 complete rounds of explicit lists.
struct FoldRun {
  unsigned destination, first, rounds, fan_bits;
  unsigned ab, cd;

  __host__ __device__ constexpr uint4 encode(unsigned window) const {
    return {window, destination | (first << 8) | ((rounds - 1) << 16), ab, cd};
  }

  __host__ __device__ static constexpr FoldRun decode(uint4 v, unsigned fan_bits) {
    return {v.y & 255, (v.y >> 8) & 255, 1 + ((v.y >> 16) & 255), fan_bits, v.z, v.w};
  }

  __host__ __device__ constexpr unsigned length(unsigned bank) const {
    return ((bank < 2 ? ab : cd) >> (16 * (bank & 1))) & 65535;
  }

  __host__ __device__ static constexpr unsigned packet(unsigned fan_bits, unsigned bank,
                                                       unsigned repeat) {
    const unsigned shift = fan_bits < 2 ? 2 - fan_bits : 0;
    return (repeat << shift) + (bank >> fan_bits);
  }
};
}  // namespace fsla::carry::blackwell
