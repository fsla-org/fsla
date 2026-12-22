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

//: One read group: up to 64 (token, term) rows of one job, its count and job in the tag.
struct alignas(16) CarryReadSlot {
  std::uint32_t tag[4];
  std::uint64_t ids_ready, released;
};

struct CarryRings {
  int writer_units[2];
  int read_units;
  int writer_batch;
  int remaining_bytes;
};

//: One shared-memory allocation for every legal execution tile of the arm.
struct CarryLayout {
  //: FIXED by the 16-wide reduction step and the token group in a routing line
  static constexpr int kUnit = 16;
  //: FIXED by a warp's 32 lanes, each holding one 32-token mask word. A window is whole pages.
  static constexpr int kPage = 32 * 32;
  //: FIXED by the header ring in the Blackwell carry layout (docs/guides/blackwell/carry.md)
  static constexpr int kHeaders = 2;
  static constexpr int kHeaderBytes = sizeof(CarrySlot);
  //: FIXED by the aligned control block: the image, the fold and read stages, the partial blocks and the slabs' captures.
  static constexpr int kControlBytes = 416 + 608;
  //: FIXED by the largest portable thread block cluster, eight CTAs.
  static constexpr int kClusterBits = 3;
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
  //: FIXED by four lists of two token strips.
  static constexpr int kMaxUnits = 8;
  //: FIXED by the overlapping producer and consumer stages
  static constexpr int kMinDepth = 2;
  //: FIXED by the two writer pairs.
  static constexpr int kWriteSchedulers = 4;
  //: FIXED by two tensor workers in each of the four lane quarters.
  static constexpr int kWorkers = 2 * 4;
  static constexpr int kReadSchedulers = 16 - 1 - kWriteSchedulers - kWorkers;
  //: FIXED by the 64-row tensor step.
  static constexpr int kGroupRows = 64;
  //: FIXED by the two lane halves of the partial slab.
  static constexpr int kPartials = 2;
  static constexpr int kReadGroups = kReadSchedulers * kMinDepth;
  static constexpr int kReadHeaderBytes = sizeof(CarryReadSlot);
  static constexpr int kMaxSlabs = kStateChannels / kNarrow / 128;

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

  //: FIXED by four bursts of 32 tokens at most: a factor, sixteen batch lines and three pieces each.
  static constexpr int kStagedBytes = 4 * 32 * (4 + 16 * 16 + 3 * 4);

  //: FIXED by the scheduler's roles. A batch is half a page of token ids and a word a burst.
  static constexpr int kListers = 2;
  //: FIXED by a window's two batches a lister and the next window's two.
  static constexpr int kBatchBits = 2;
  static constexpr int kBatches = 1 << kBatchBits;
  static constexpr int kBatchTokens = kPage / 2;
  static constexpr int kBatchBursts = 2 * 32;
  static constexpr int kListedBytes =
      kListers * kBatches * (kBatchTokens + kBatchBursts) * static_cast<int>(sizeof(std::uint32_t));

  FSLA_CARRY_LAYOUT_FN constexpr int packet_bytes() const {
    return kWorkers * kMinDepth * 32 * (kUnit + levels * 4);
  }

  FSLA_CARRY_LAYOUT_FN constexpr int swizzle_bytes() const { return share * 2 * 8; }

  //: FIXED by the 16-byte start alignment of every named shared tile.
  static constexpr unsigned kTileAlignment = 16;

  FSLA_CARRY_LAYOUT_FN constexpr int payload_slack() const {
    return swizzle_bytes() - kTileAlignment;
  }

  FSLA_CARRY_LAYOUT_FN constexpr int fixed_bytes() const {
    return image_bytes() + payload_slack() + ones_bytes() + kControlBytes
           + kStreams * kHeaders * kHeaderBytes + leaves() * static_cast<int>(sizeof(std::uint32_t))
           + packet_bytes() + kStagedBytes + kListedBytes
           + (kStreams * kHeaders * kMaxUnits * kUnit + kReadGroups * kGroupRows) * 4
           + kReadGroups * kReadHeaderBytes;
  }

  FSLA_CARRY_LAYOUT_FN constexpr int minimum_bytes() const {
    return fixed_bytes() + kHeaders * kStreams * ones_bytes();
  }

  FSLA_CARRY_LAYOUT_FN constexpr CarryRings partition(int capacity, int writers) const {
    const int room = capacity - fixed_bytes();
    const int cost = writers * kHeaders * ones_bytes();
    if (room < cost) return {};
    const int power = (room >= 2 * cost) + (room >= 4 * cost) + (room >= 8 * cost);
    const int units = kHeaders << power;
    return {{units, writers == 2 ? units : 0},
            kReadGroups * kGroupRows / kUnit,
            kUnit << power,
            room - (cost << power)};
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
