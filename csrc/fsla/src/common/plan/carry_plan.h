// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The private plan and its allocation bound (docs/specs/kernels/carry_plan/blackwell.md).
#pragma once

#include <cstdint>
#include <limits>

#include "plan/carry_layout.h"

namespace fsla::plan {

//: FIXED by the read term limit
inline constexpr int kMaxReadTerms = 16;
inline constexpr int kCarryMaxLevels = CarryLayout::kMaxLevels;

struct CarryTraversal {
  std::uint16_t extent[kCarryMaxLevels];
  std::uint8_t order[kCarryMaxLevels];
  int lines;
};

//: Each range base counts digits. Multiply by the number of write batch-heads and token words
//: for its word offset from the end of the record.
struct alignas(128) CarryPlan {
  std::uint16_t box[kCarryMaxLevels];
  CarryTraversal fold, read;
  CarryRings rings;
  std::uint32_t range_base[kMaxReadTerms + 1][kCarryMaxLevels];
  //: The cluster box holds its CTAs' fold boxes and, cut the read side's way, their read boxes.
  std::uint16_t cluster[kCarryMaxLevels];
  std::uint16_t read_box[kCarryMaxLevels];
};

struct CarryShape {
  std::int64_t levels, digits, masked_digits, read_terms;

  constexpr std::int64_t mask_bytes(std::int64_t tokens) const {
    return masked_digits * ((tokens + 31) / 32) * sizeof(std::uint32_t);
  }

  constexpr std::int64_t workspace(std::int64_t heads, std::int64_t tokens) const {
    const std::int64_t record = sizeof(CarryPlan);
    const auto masks = mask_bytes(tokens);
    if (masks && heads > (std::numeric_limits<std::int64_t>::max() - record) / masks) return 0;
    return record + masks * heads;
  }
};

//: The shape at the public boundary, before any byte products. An empty result refuses the call.
template <class Widths, class Masks>
constexpr CarryShape carry_shape(const Widths& widths, const Masks& masked,
                                 std::int64_t batch_terms, std::int64_t writers) {
  if (!widths.size() || widths.size() > kCarryMaxLevels || masked.size() != 2 || writers < 1
      || batch_terms < writers || batch_terms % writers || batch_terms / writers > kMaxReadTerms)
    return {};
  const auto levels = static_cast<std::int64_t>(widths.size());
  for (auto bits : masked)
    if (bits < 0 || bits >= (1 << levels)) return {};
  CarryShape out{levels, 0, 0, batch_terms / writers};
  for (int i = 0; i < levels; ++i) {
    const auto width = widths[i];
    if (width < CarryLayout::kUnit || width > CarryLayout::kMaxDigitLines * CarryLayout::kUnit
        || (width & (width - 1)))
      return {};
    out.digits += width;
    if (masked[0] & (1 << i)) out.masked_digits += out.read_terms * width;
    if (masked[1] & (1 << i)) out.masked_digits += width;
  }
  return out;
}

}  // namespace fsla::plan
