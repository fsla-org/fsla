// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Host round trip from a sizing request to the ranges seen by the launch.
#include <cstdint>
#include <iostream>
#include <optional>

#include "produce_prefill_backward/panel.h"

int main() {
  using Layout = fsla::produce_prefill_backward::PanelLayout;
  std::int64_t batch, tokens, heads, routed, gains, edges, limit;
  while (std::cin >> batch >> tokens >> heads >> routed >> gains >> edges >> limit) {
    const auto layout = Layout::of(batch, tokens, heads, routed, gains, edges);
    const auto plan = layout.select(limit == -1 ? std::nullopt : std::optional{limit});
    if (!plan) {
      std::cout << "refused\n";
      continue;
    }
    const auto payload = plan->capacity() * layout.tile_bytes();
    const auto launch = layout.recover(payload);
    if (!launch || launch->panels != plan->panels || layout.recover(payload - 1)
        || layout.recover(payload + 1) || layout.recover(INT64_MAX))
      return 1;
    std::cout << payload << ' ' << layout.alignment() << ' ' << layout.pitch << ' '
              << layout.z_bytes(plan->capacity());
    for (std::int64_t i = 0; i < launch->panels; ++i) {
      const auto span = launch->range(i);
      std::cout << ' ' << span.first << ' ' << span.count;
    }
    std::cout << '\n';
  }
  return std::cin.eof() ? 0 : 1;
}
