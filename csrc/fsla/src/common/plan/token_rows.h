// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace fsla::plan {

constexpr bool token_rows_fit(std::int64_t planes, std::int64_t tokens) {
  return tokens > 0 && planes > 0 && planes <= INT32_MAX / tokens;
}

constexpr std::int64_t padded_rows(int logical, int tile) {
  return (std::int64_t{logical} + tile - 1) / tile * tile;
}

}  // namespace fsla::plan
