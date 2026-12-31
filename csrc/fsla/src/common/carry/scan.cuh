// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Window visits and the channel-contiguous contraction image.
#pragma once

#include "common/carry/program.cuh"
#include "common/atoms/warp.cuh"
#include "plan/carry_backward.h"

namespace fsla::carry {

//: Each rank has a private transfer binding and a checkpoint that outlives
//: either phase. All fields are warp-uniform. The coordinates stay disjoint.
struct RankRecord {
  uint4 transfer, shape, window;
  unsigned completed, position, flip, reserved;
};

struct ScanControl {
  using Layout = plan::CarryBlock;
  uint4 selectors[Layout::kSchedulers * Layout::kPacket];
  unsigned coordinates[Layout::kWorkers][Layout::kQuarter];
  RankRecord ranks[Layout::kWorkers];

  __host__ __device__ static constexpr unsigned rank(unsigned team, unsigned part) {
    return offsetof(ScanControl, ranks) + sizeof(RankRecord) * (team * Layout::kStreamWarps + part);
  }
};

static_assert(sizeof(ScanControl) == plan::CarryBlock::kControlBytes);

struct ScanClock {
  unsigned windows;
  bool boundary;

  __host__ __device__ constexpr bool deposit(unsigned visit) const {
    return boundary || visit + 1 < windows;
  }

  __host__ __device__ constexpr bool contract(unsigned visit) const {
    return boundary || visit > 0;
  }

  __host__ __device__ constexpr bool active(unsigned phase) const {
    return phase & 1 ? contract(phase >> 1) : deposit(phase >> 1);
  }

  __host__ __device__ constexpr unsigned generation(unsigned visit) const {
    return (visit - !boundary) & 1;
  }
};

//: Exchange just the high leading bits and the varying secondary bits.
//: Tile, cluster peer and the low four bits of the leading digit stay fixed.
struct Rectangle {
  unsigned lines, height;
  static constexpr unsigned kWidth = plan::CarryBlock::kPacket;

  __host__ __device__ constexpr unsigned place(unsigned leaf) const {
    const unsigned high = lines * height * kWidth;
    const auto group = leaf & ~(high - 1);
    const auto a = (leaf / kWidth) & (lines - 1);
    const auto b = (leaf >> (4 + plan_shift(lines))) & (height - 1);
    return group | ((a * height + b) * kWidth) | (leaf & (kWidth - 1));
  }

  __host__ __device__ constexpr unsigned origin(unsigned index) const {
    const auto group = index & ~(lines - 1);
    return (group * height + (index & (lines - 1))) * kWidth;
  }

 private:
  __host__ __device__ static constexpr unsigned plan_shift(unsigned power) {
#ifdef __CUDA_ARCH__
    return ops::last_set(power);
#else
    return plan::carry_shift(power);
#endif
  }
};

}  // namespace fsla::carry
