// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The carry's per-arm allocation and the planner's bounds (docs/guides/blackwell/carry.md).
#pragma once

#include <cstdint>

namespace fsla::plan {

struct CarryRings {
  int windows, slots;
  int mask_bytes, digit_bytes;
  int spare_bytes;
};

struct CarryLayout {
  //: FIXED by routing line, mask page, portable cluster size and descriptor limits.
  static constexpr int kUnit = 16;
  static constexpr int kPage = 32 * 32;
  //: FIXED by the eight-CTA portable cluster limit.
  static constexpr int kClusterBits = 3;
  static constexpr int kMaxDigitLines = 256 / kUnit;
  //: FIXED by the prefill descriptor schema.
  static constexpr int kMaxLevels = 4;
  //: FIXED by the BF16 mass increment and 128-byte value slice.
  static constexpr int kDen = 8;
  static constexpr int kWide = 128 / sizeof(std::uint16_t);
  static constexpr int kStateChannels = 512 * kWide;
};

#if defined(__CUDACC__)
#define FSLA_PAIR_FN __host__ __device__
#else
#define FSLA_PAIR_FN
#endif

struct CarryPair {
  //: FIXED by two CTAs, warp quarters, BF16 lines and the three channel shares.
  static constexpr int kMembers = 2;
  static constexpr int kQuarter = 2 * CarryLayout::kUnit;
  static constexpr int kOctet = CarryLayout::kUnit / sizeof(std::uint16_t);
  static constexpr int kSmall = kQuarter / 2;
  static constexpr int kLarge = kQuarter * 2;
  static constexpr int kBounds[] = {kMembers * kSmall, kMembers* kQuarter, kMembers* kLarge};
  static constexpr int kShares = sizeof(kBounds) / sizeof(kBounds[0]);
  static constexpr int kPacket = CarryLayout::kUnit;
  static constexpr int kK = 2 * kPacket;
  //: FIXED by the 32-warp role partition and register grants.
  static constexpr int kSchedulers = 4, kTransfers = 8, kReaders = 16 + kTransfers;
  static constexpr int kStateWarp = kSchedulers + kReaders, kWarps = kStateWarp + 4;
  static constexpr int kRegisters = 64, kTransferRegs = 48;
  static constexpr int kSchedulerRegs =
      kRegisters + kTransfers / kSchedulers * (kRegisters - kTransferRegs);
  static_assert(kWarps == 32 && kSchedulerRegs == kRegisters + kQuarter);

  //: FIXED by the mask, program and control arena and two landings per operand.
  static constexpr int kPrefixBytes = 56 * 1024;
  static constexpr int kRequiredBytes = 224 * 1024;
  static constexpr int kMaskWords = 4 * CarryLayout::kPage / kQuarter;
  static constexpr int kMaskBytes = kQuarter * kMaskWords * sizeof(std::uint32_t);

  int share;

  static constexpr int width(int channels) {
    return channels <= kBounds[0] ? kSmall : channels <= kBounds[1] ? kQuarter : kLarge;
  }

  FSLA_PAIR_FN constexpr int leaves() const { return CarryLayout::kStateChannels / share; }

  FSLA_PAIR_FN constexpr int volume_bits(int total) const {
    const int max_bits = share == kSmall ? 11 : share == kQuarter ? 10 : 9;
    return total < max_bits ? total : max_bits;
  }

  FSLA_PAIR_FN constexpr int passes() const { return share == kLarge ? 2 : 1; }

  FSLA_PAIR_FN constexpr int read_n() const { return kMembers * (share + CarryLayout::kDen); }

  //: FIXED by three equal banks in the 384-column state.
  static constexpr int kMaxFragment = 128;

  FSLA_PAIR_FN constexpr int fragment(int span) const {
    const int cap = kMaxFragment / passes();
    return span < cap ? span : cap;
  }

  FSLA_PAIR_FN constexpr int steps(int n) const {
    return passes() == 2 || n == kMaxFragment ? 2 : 4;
  }
};

}  // namespace fsla::plan

#undef FSLA_PAIR_FN
