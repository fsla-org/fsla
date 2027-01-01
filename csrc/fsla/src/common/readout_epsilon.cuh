// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <limits>

namespace fsla {

constexpr bool readout_epsilon_fits(double eps) {
  return eps >= std::numeric_limits<float>::min() && eps <= std::numeric_limits<float>::max()
         && static_cast<float>(eps) < 0x1p103f;
}

static_assert(readout_epsilon_fits(0x1.fffffep102));
static_assert(!readout_epsilon_fits(0x1.ffffffp102));

}  // namespace fsla
