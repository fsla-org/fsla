// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Physical cluster admission for the forward and backward numerical kernels.
#pragma once

#include <cstdint>

namespace fsla::carry {

template <class Residency>
constexpr unsigned physical_cluster(std::int64_t blocks, std::int64_t boxes_per_writer, int sms,
                                    unsigned limit, Residency resident_clusters) {
  constexpr int kLocalWavesPerExtra = 4;
  const auto local = 1 + (blocks - 1) / sms;
  const auto budget = local + local / kLocalWavesPerExtra;
  for (unsigned width = limit; width > 1; width /= 2) {
    if (boxes_per_writer % width) continue;
    const auto resident = resident_clusters(width);
    if (resident <= 0) continue;
    const auto capacity = std::int64_t{resident} * width;
    if (1 + (blocks - 1) / capacity <= budget) return width;
  }
  return 1;
}

}  // namespace fsla::carry
