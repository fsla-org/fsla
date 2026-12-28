// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace fsla::carry_plan::blackwell {

struct PlanStamps {
  static constexpr std::uint32_t kGeometry = 0, kPublication = 1, kRanges = 2;
  static constexpr std::uint32_t kCapacity = 2 * 2 + 3;

  template <class Record>
  static void declare(Record& rec) {
    rec.name(kGeometry, "geometry");
    rec.name(kPublication, "publication");
    rec.name(kRanges, "ranges");
  }
};

}  // namespace fsla::carry_plan::blackwell
