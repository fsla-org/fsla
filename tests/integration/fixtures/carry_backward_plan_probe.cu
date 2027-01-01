// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Round-trip the production scan allocation across legal packet and box sizes.
#include <algorithm>
#include <cstdio>

#include "plan/carry_backward.h"

namespace {
using namespace fsla::plan;

template <int Depth, unsigned Share>
void emit() {
  constexpr auto cap = CarryShapeLayout<Share>::kVolume;
  constexpr int window = CarryBlock::kWindow;
  const unsigned first = std::min(cap, 1u << (4 * Depth));
  const unsigned last = std::min(cap, 1u << std::min(8 * Depth, 30));
  for (unsigned v = first; v <= last; v *= 2) {
    for (unsigned f = 16; f <= v; f *= 2) {
      for (unsigned a = 16; a <= std::min(f, 256u); a *= 2) {
        if (f / a > (1u << (8 * (Depth - 1)))) continue;
        const auto fold = carry_shift(a) | (carry_shift(f / a) << 8);
        for (bool reverse : {false, true}) {
          const unsigned h = Depth > 1 && v >= 256 ? 16 : 1;
          const auto read = carry_shift(16) | (carry_shift(h) << 8);
          auto route = deposit_route<Depth, Share>(v, fold, read);
          route.read_pitch = 128 * 32 * Depth;
          route.band = 16 * h;
          const auto scan = scan_layout<Share>(route, window + 1, 16, reverse, 0, 1, 16, h);
          std::printf("%d %u %u %u %u %d %u %u %u %u %u %u %u %u %u %u %u %u %u %u\n", Depth,
                      Share, v, f, a, int(reverse), route.workers, scan.destinations, scan.shards,
                      scan.operand, scan.deposit_bytes, scan.seeds, scan.selectors, scan.backup,
                      scan.shared_end, scan.input, scan.mass, scan.result, scan.result_stride,
                      scan.tensor_end);
        }
      }
    }
  }
}

template <int Depth>
void depth() {
  emit<Depth, 32>();
  emit<Depth, 64>();
}
}  // namespace

int main() {
  depth<1>();
  depth<2>();
  depth<3>();
  depth<4>();
}
