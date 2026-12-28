// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#define FSLA_PRODUCE_GEOMETRY_FN __host__ __device__
#else
#define FSLA_PRODUCE_GEOMETRY_FN
#endif

namespace fsla::plan {
struct ProduceGeometry {
  static constexpr int kMaxLevels = 4, kMaxTerms = 16;
  static constexpr int kMaxRows = kMaxLevels * (1 + kMaxTerms), kMaxGains = 1 + kMaxTerms;
  //: FIXED by the tensor step's widest N and its granule.
  static constexpr int kTileColumns = 256, kColumnGranule = 8;
  static constexpr int kCopyMapShift = 8, kCopyColumnShift = 2 * kCopyMapShift;
  static constexpr std::uint32_t kCopyField = (1u << kCopyMapShift) - 1;
  static constexpr std::uint8_t kRouting = 0, kValues = 1;
  //: FIXED by a 16-byte line of unsigned routing digits.
  static constexpr int kBlockDigits = 16;

  static constexpr bool valid_hidden(std::int64_t hidden) {
    return hidden >= kColumnGranule && hidden <= INT32_MAX && hidden % kColumnGranule == 0;
  }

  //: Tiled tensor maps encode each global byte stride in fewer than 40 bits.
  static constexpr std::int64_t kMaxMapStride = (std::int64_t{1} << 40) - 1;

  static constexpr bool hidden_stride_fits(std::int64_t length, std::int64_t hidden) {
    return length > 0 && hidden > 0 && length <= kMaxMapStride / 2 / hidden;
  }

  static constexpr int kStageK = 64, kLineBytes = 2 * kStageK;

  FSLA_PRODUCE_GEOMETRY_FN static constexpr int rounded(int columns, int granule = kColumnGranule) {
    return (columns + granule - 1) / granule * granule;
  }

  FSLA_PRODUCE_GEOMETRY_FN static constexpr int stages(int hidden) {
    return 1 + (hidden - 1) / kStageK;
  }
};
}  // namespace fsla::plan

#undef FSLA_PRODUCE_GEOMETRY_FN
