// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The compiled carry arms and planner occupancy (docs/specs/kernels/carry/blackwell.md).
#pragma once

#include <cstdint>
#include <vector>

namespace fsla::plan {
struct CarryCall;
}

namespace fsla::carry {

std::vector<std::vector<std::int64_t>> arms();

int cluster_bits(const plan::CarryCall& call, std::int64_t heads, int sms);

namespace blackwell {

template <int Depth, int Share, int Window, int Stamp>
int resident_clusters(int cluster);

}  // namespace blackwell
}  // namespace fsla::carry
