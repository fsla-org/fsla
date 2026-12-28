// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <bit>
#include <cstdint>

namespace fsla::plan {

struct CarryLayout {
  //: FIXED by routing line, mask page, descriptor limits.
  static constexpr int kUnit = 16, kMaxLevels = 4;
  static constexpr int kPage = 32 * 32;
  static constexpr int kMaxDigitLines = 256 / kUnit;
  //: FIXED by the BF16 mass increment and 128-byte value slice.
  static constexpr int kDen = 8;
  static constexpr int kWide = 128 / sizeof(std::uint16_t);
  static constexpr int kStateChannels = 512 * kWide;
};

inline constexpr int kCarryMaxLevels = CarryLayout::kMaxLevels;

struct CarryTraversal {
  std::uint16_t extent[kCarryMaxLevels];
  std::uint8_t order[kCarryMaxLevels];
  int lines;
};

struct CarryBlock {
  //: FIXED by one 32-channel tensor quarter per value fragment.
  static constexpr int kQuarter = 32;
  static constexpr int kPacket = CarryLayout::kUnit;
  static constexpr int kVolume = CarryLayout::kStateChannels / kQuarter;
  static constexpr int kVolumeBits = std::countr_zero(unsigned(kVolume));
  static_assert(kVolume == 1 << kVolumeBits);
  static constexpr int kMaxFragment = 4 * kQuarter;
  //: FIXED by the four streams, four tensor quarters and four-CTA launch envelope.
  static constexpr unsigned kSchedulers = 4, kStreamWarps = 4, kMaxCluster = 4;
  static constexpr unsigned kWorkers = kSchedulers * kStreamWarps;
  static constexpr unsigned kWarps = kSchedulers + kWorkers;
  //: FIXED by the 20-warp register grant and minimum shared allocation.
  static constexpr int kRegisters = 96;
  static constexpr unsigned kPrefixBytes = 16 * 1024, kRequiredBytes = 224 * 1024;
  static constexpr unsigned kImageBytes = kVolume * 2 * (kQuarter + CarryLayout::kDen);
  static constexpr unsigned kRoutesBytes = kVolume * 3 * sizeof(std::uint32_t);
  static constexpr unsigned kControlBytes = 4 * 1024;
  static constexpr unsigned kFixedBytes = kPrefixBytes + kImageBytes + kRoutesBytes + kControlBytes;
  static constexpr unsigned kWindow = 4 * CarryLayout::kPage;
  static constexpr unsigned kMaskWords = kWindow / kQuarter;
  static constexpr unsigned kWindowPackets = kWindow / kPacket;
  static constexpr unsigned kReadRows = kStreamWarps * kQuarter;
  static constexpr unsigned kWindowStripes = kWindow / kReadRows;
  static constexpr unsigned kMassBytes = kReadRows * CarryLayout::kDen * sizeof(float);
  static constexpr unsigned kCoordinates = kQuarter * sizeof(std::uint32_t);

  static constexpr unsigned kPayloadBytes = kQuarter * kPacket * sizeof(std::uint16_t);
  static constexpr unsigned kDeliveryBytes = (kQuarter + 2) * CarryLayout::kUnit + kPayloadBytes;
  //: FIXED by two packet pages of 512 halfwords and the list alignment skew.
  static constexpr unsigned kStagingBytes = 2 * kPayloadBytes + 128;
  //: FIXED by one delivery credit per producer and two tensor inputs per team.
  static constexpr unsigned kDeliveryDepth = 1, kReadBatch = 2;
};

}  // namespace fsla::plan
