// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Host round trip from a sizing request to the ranges seen by the launch.
#include <cstdint>
#include <iostream>
#include <optional>

#include "produce_prefill_backward/panel.h"
#include "produce_prefill_backward/workspace_plan.h"

namespace {
using fsla::produce_prefill_backward::PanelLayout;
using fsla::produce_prefill_backward::WorkspacePlan;

//: A query may return an allocation smaller than the allowance. Reconstruct
//: the choices from that allocation alone, including packing and split sizes.
bool workspace_roundtrip() {
  for (const auto hidden : {128, 512, 1024})
    for (const auto routed : {3, 230, 512, 4096})
      for (const auto tiles : {1, 4, 9, 51})
        for (int edges = 0; edges < 32; ++edges) {
          constexpr auto heads = 3, gains = 3, values = 192;
          const auto layout = PanelLayout::of(1, tiles * PanelLayout::kRows, heads, routed, gains, edges);
          const WorkspacePlan::Geometry geometry{layout, hidden, heads * (routed + gains), values, 148, edges};
          const auto minimum = WorkspacePlan::select(geometry, std::nullopt);
          if (!minimum) return false;
          const auto begin = minimum->payload + minimum->alignment - 1;
          const auto plane = 4 * hidden * heads * (routed + gains);
          for (auto cap : {begin, begin + 1, begin + 3 * layout.tile_bytes(),
                           begin + tiles * layout.tile_bytes() + plane, std::int64_t{INT64_MAX}}) {
            const auto sized = WorkspacePlan::select(geometry, cap);
            if (!sized || sized->payload + sized->alignment - 1 > cap) return false;
            const auto launched = WorkspacePlan::recover(geometry, sized->payload, sized->alignment);
            if (!launched || launched->schedule.panels != sized->schedule.panels
                || launched->route_slices != sized->route_slices
                || launched->value_slices != sized->value_slices
                || launched->value.bytes != sized->value.bytes
                || launched->bias.bytes != sized->bias.bytes
                || (sized->value.bytes && sized->value.offset % sized->alignment)) {
              std::cerr << "invalid workspace roundtrip " << hidden << ' ' << routed << ' '
                        << tiles << ' ' << edges << ' ' << cap << '\n';
              return false;
            }
          }
        }
  return true;
}

bool grid_limits() {
  constexpr auto route = PanelLayout::kRouteWeights;
  constexpr auto hidden = PanelLayout::kHidden;
  constexpr auto value = WorkspacePlan::kValueWeights;
  constexpr WorkspacePlan::Geometry too_many_weights{
      {1, 65536, 0}, 1 << 30, 65536, 1024, 148, route};
  if (WorkspacePlan::select(too_many_weights, std::nullopt)) return false;

  constexpr WorkspacePlan::Geometry many_hidden{
      {300, 16, 0}, INT32_MAX - 7, 16, 8, 148, hidden};
  const auto panel = WorkspacePlan::select(many_hidden, INT64_MAX);
  if (!panel || panel->schedule.panels <= 1
      || WorkspacePlan::grid(many_hidden).hidden(panel->schedule.capacity()) > INT32_MAX
      || !WorkspacePlan::recover(many_hidden, panel->payload, panel->alignment))
    return false;

  constexpr WorkspacePlan::Geometry huge_finish{{16, 0, 0}, 1 << 24, 16, 32768, 1 << 28, value};
  const auto weights = WorkspacePlan::select(huge_finish, INT64_MAX);
  return weights && weights->value_slices == 1 && weights->payload == 0;
}
}  // namespace

int main() {
  if (!workspace_roundtrip() || !grid_limits()) return 1;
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
