// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The carry's per-arm allocation and the planner's bounds (docs/guides/blackwell/carry.md).
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define FSLA_CARRY_LAYOUT_FN __host__ __device__
#else
#define FSLA_CARRY_LAYOUT_FN
#endif

namespace fsla::plan {

struct alignas(16) CarrySlot {
  std::uint32_t stripe[4];
  std::uint64_t values_ready, released, header_ready;
};

struct CarryRings {
  int writer_units[2];
  int read_units;
  int writer_batch;
  int remaining_bytes;
};

//: One shared-memory allocation for every legal execution tile of the arm. The device chooses
//: how many gathered value groups fit per destination.
struct CarryLayout {
  //: FIXED by the 16-wide reduction step and the token group in a routing line
  static constexpr int kUnit = 16;
  //: FIXED by the header ring in the Blackwell carry layout (docs/guides/blackwell/carry.md)
  static constexpr int kHeaders = 2;
  static constexpr int kHeaderBytes = sizeof(CarrySlot);
  //: FIXED by the aligned control block containing the image and four fold exchanges.
  static constexpr int kControlBytes = 128;
  //: FIXED by the two paired writer streams
  static constexpr int kStreams = 2;
  static constexpr int kMaxDigitLines = 256 / kUnit;
  //: FIXED by the prefill descriptor schema
  static constexpr int kMaxLevels = 4;
  //: FIXED by the smallest BF16 N increment in a fused mass step
  static constexpr int kDen = 8;
  //: FIXED by the single value slice in a 128-byte BF16 swizzle
  static constexpr int kWide = 64;
  //: FIXED by the state format group
  static constexpr int kNarrow = 32;
  static constexpr int kStateChannels = 512 * kWide;
  //: FIXED by four lists of two token strips, seven private readers and four fold warps.
  static constexpr int kMaxUnits = 8;
  //: FIXED by two warpgroups sharing a single issuer warp.
  static constexpr int kReaders = 7;
  //: FIXED by four 32-lane owners of the 128-row state slab.
  static constexpr int kFoldWarps = 4;
  //: FIXED by the overlapping producer and consumer stages
  static constexpr int kMinDepth = 2;

  int levels;
  int share;

  FSLA_CARRY_LAYOUT_FN constexpr int leaves() const { return kStateChannels / share; }

  FSLA_CARRY_LAYOUT_FN constexpr int volume_bits(int total) const {
    int limit = 0;
    for (int n = leaves(); n > 1; n >>= 1) ++limit;
    return total < limit ? total : limit;
  }

  FSLA_CARRY_LAYOUT_FN constexpr int slices(int channels) const {
    return (channels + share - 1) / share;
  }

  FSLA_CARRY_LAYOUT_FN constexpr int image_bytes() const {
    return leaves() / kUnit * (2 * (share + kDen) + 8) * kUnit;
  }

  FSLA_CARRY_LAYOUT_FN constexpr int ones_bytes() const { return kUnit * share * 2; }

  FSLA_CARRY_LAYOUT_FN constexpr int packet_bytes() const {
    return kFoldWarps * kMinDepth * 32 * (kUnit + levels * 4);
  }

  //: A BF16 value row times eight rows is one complete swizzle period.
  FSLA_CARRY_LAYOUT_FN constexpr int swizzle_bytes() const { return share * 2 * 8; }

  //: FIXED by the 16-byte start alignment of every named shared tile.
  static constexpr unsigned kTileAlignment = 16;

  FSLA_CARRY_LAYOUT_FN constexpr int payload_slack() const {
    return swizzle_bytes() - kTileAlignment;
  }

  FSLA_CARRY_LAYOUT_FN constexpr int fixed_bytes() const {
    return image_bytes() + payload_slack() + ones_bytes() + kControlBytes
           + kStreams * kHeaders * kHeaderBytes + leaves() * static_cast<int>(sizeof(std::uint16_t))
           + packet_bytes() + (kStreams * kHeaders * kMaxUnits + kReaders * 2) * kUnit * 4;
  }

  FSLA_CARRY_LAYOUT_FN constexpr int minimum_bytes() const {
    return fixed_bytes() + kHeaders * kStreams * ones_bytes();
  }

  //: Keep both generations. Fit as many whole writer strips as the pair can consume.
  FSLA_CARRY_LAYOUT_FN constexpr CarryRings partition(int capacity, int writers) const {
    const int room = capacity - fixed_bytes();
    const int cost = writers * kHeaders * ones_bytes();
    if (room < cost) return {};
    const int power = (room >= 2 * cost) + (room >= 4 * cost) + (room >= 8 * cost);
    const int units = kHeaders << power;
    return {
        {units, writers == 2 ? units : 0}, kReaders * 2, kUnit << power, room - (cost << power)};
  }
};

namespace carry_layout_proof {

constexpr bool minimum_fits() {
  using L = CarryLayout;
  for (int d = 1; d <= L::kMaxLevels; ++d) {
    for (int share = L::kNarrow; share <= L::kWide; share *= 2) {
      const L layout{d, share};
      const int minimum = layout.minimum_bytes();
      const auto fit = layout.partition(minimum, 2);
      if (fit.writer_batch != L::kUnit || fit.remaining_bytes != 0
          || fit.writer_units[0] != L::kMinDepth || fit.writer_units[1] != L::kMinDepth)
        return false;
      if (layout.partition(minimum - 1, 2).writer_batch != 0) return false;
    }
  }
  return true;
}

static_assert(minimum_fits());

}  // namespace carry_layout_proof
}  // namespace fsla::plan

#undef FSLA_CARRY_LAYOUT_FN
