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
};

struct CarryBlock {
  //: FIXED by one 32-channel tensor quarter per value fragment.
  static constexpr int kQuarter = 32;

  static constexpr int share(std::int64_t channels) {
    return channels >= CarryLayout::kWide ? CarryLayout::kWide : kQuarter;
  }

  static constexpr int kPacket = CarryLayout::kUnit;
  static constexpr int kVolume = CarryLayout::kStateChannels / kQuarter;
  static constexpr int kVolumeBits = std::countr_zero(unsigned(kVolume));
  static_assert(kVolume == 1 << kVolumeBits);
  static constexpr int kMaxFragment = 4 * kQuarter;
  //: FIXED by the four streams, four tensor quarters and sixteen-CTA launch envelope.
  static constexpr unsigned kSchedulers = 4, kStreamWarps = 4, kMaxCluster = 16;
  static constexpr unsigned kReadTeams = kSchedulers / 2;
  static constexpr unsigned kWorkers = kSchedulers * kStreamWarps;

  //: The scans keep the four state-owning groups. Forward adds a
  //: digit-transfer group to each team. Admission uses the CTA entry
  //: allocation, before the groups redistribute registers.
  struct Scan {
    static constexpr unsigned kWarps = kSchedulers + kWorkers;
    //: FIXED entry grant for the twenty-warp scan.
    static constexpr int kRegisters = 96;
  };

  struct Forward {
    static constexpr unsigned kRoleWarps = kReadTeams * kStreamWarps;
    static constexpr unsigned kValues = kSchedulers;
    static constexpr unsigned kExpand = kValues + kRoleWarps;
    static constexpr unsigned kDigits = kExpand + kRoleWarps;
    static constexpr unsigned kWarps = kDigits + kRoleWarps;
    static constexpr unsigned kParticipants = kWarps - kSchedulers;
    static constexpr unsigned kTeamWarps = kParticipants / kReadTeams;
    static constexpr int kRegisters = 72, kDigitGrant = 40, kValueGrant = 64, kComputeGrant = 96;
    static_assert(kDigits == kSchedulers + kWorkers);
    static_assert(kRoleWarps * (kDigitGrant + kValueGrant + kComputeGrant)
                      + kSchedulers * kComputeGrant
                  <= kWarps * kRegisters);
  };

  //: FIXED limit on projected words kept live by the read worker, independent of the grant.
  static constexpr int kProjectionWords = 28;
  static constexpr unsigned kPrefixBytes = 16 * 1024, kRequiredBytes = 224 * 1024;
  static constexpr unsigned kImageBytes = kVolume * 2 * (kQuarter + CarryLayout::kDen);
  static constexpr unsigned kRoutesBytes = kVolume * 3 * sizeof(std::uint32_t);
  static constexpr unsigned kControlBytes = 4 * 1024;
  static constexpr unsigned kFixedBytes = kPrefixBytes + kImageBytes + kRoutesBytes + kControlBytes;
  static constexpr unsigned kWindow = 4 * CarryLayout::kPage;
  static constexpr unsigned kMaskWords = kWindow / kQuarter;
  static constexpr unsigned kWindowPackets = kWindow / kPacket;
  static constexpr unsigned kReadRows = kStreamWarps * kQuarter;
  //: FIXED by one warp snapshot of four eight-word instructions.
  static constexpr unsigned kRuns = 4;
  static constexpr unsigned kCoordinates = kQuarter * sizeof(std::uint32_t);

  static constexpr unsigned kPayloadBytes = kQuarter * kPacket * sizeof(std::uint16_t);
  static constexpr unsigned kDeliveryBytes = (2 * kRuns + 2) * CarryLayout::kUnit + kPayloadBytes;
  //: FIXED by two packet pages of 512 halfwords and the list alignment skew.
  static constexpr unsigned kStagingBytes = 2 * kPayloadBytes + 128;
  //: FIXED by two rank tables, a second delivery slot and 128-byte alignment.
  static constexpr unsigned kDeliveryDepth = 2;
  static constexpr unsigned kPhaseBytes = 2 * kStreamWarps * 2 * CarryLayout::kUnit;
  static constexpr unsigned kScratchBytes = (kPhaseBytes + kDeliveryBytes + 127) & ~127u;
  //: State, sparse metadata and the four persistent mass octets stay live.
  static constexpr unsigned kOperandColumns =
      512 - CarryLayout::kStateChannels / kReadRows - (1 + kSchedulers) * CarryLayout::kDen;
  static constexpr unsigned kOperandBase = kFixedBytes + kSchedulers * kScratchBytes;
};

//: The tensor has 128 rows. A wider bank holds more channels of fewer
//: leaves, preserving the same number of FP32 state slots.
template <unsigned Share>
struct CarryShapeLayout {
  static_assert(Share == CarryBlock::kQuarter || Share == CarryLayout::kWide);
  static constexpr unsigned kParts = Share / CarryBlock::kQuarter;
  static constexpr unsigned kBanks = CarryBlock::kStreamWarps / kParts;
  static constexpr unsigned kVolume = CarryLayout::kStateChannels / Share;
  static constexpr unsigned kVolumeBits = std::countr_zero(kVolume);
  static constexpr unsigned kImageBytes = kVolume * 2 * (Share + CarryLayout::kDen);
  static constexpr unsigned kSegment = kVolume / (Share / 8);
  static constexpr unsigned kReadWarp = CarryBlock::kQuarter;
  static constexpr unsigned kPartialSlots = CarryBlock::kSchedulers / kParts;
};

}  // namespace fsla::plan
