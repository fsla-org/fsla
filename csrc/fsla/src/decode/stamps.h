// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The decode step's Warpline sites, shared by the kernel and its record writer.
#pragma once

#include <cstdint>
#include <string>

#include "warpline/host.hpp"

namespace fsla::decode::stamps {

enum Site : std::uint32_t { kMaskJoin = 1, kListJoin };

//: Launch edges use two entries each. Each of up to two visits on the timing cells adds two phase boundaries.
inline constexpr unsigned kCapacity = 2 * 2 + 2 * 2;

inline void declare(warpline::host::Record& record, const std::string& kernel, std::int64_t) {
  if (kernel != "decode_kernel") return;
  record.name(kMaskJoin, "mask_join");
  record.name(kListJoin, "list_join");
}

}  // namespace fsla::decode::stamps
