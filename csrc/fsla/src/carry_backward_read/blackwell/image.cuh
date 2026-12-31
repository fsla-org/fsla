// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Both operands of the channel contraction have one swizzled channel row per token or leaf.
#pragma once

#include "carry/blackwell/image.cuh"
#include "common/carry/scan.cuh"

namespace fsla::carry_backward_read::blackwell {

template <unsigned Share>
struct EntryImage {
  using Shape = plan::CarryShapeLayout<Share>;
  using Base = carry::blackwell::ReadImage<Share>;
  static constexpr unsigned kImage = plan::CarryBlock::kPrefixBytes;
  static constexpr unsigned kMass = kImage + Shape::kVolume * Share * sizeof(std::uint16_t);
  static constexpr unsigned kBytes = Shape::kVolume * (2 * Share + sizeof(float));
  static constexpr unsigned kTable = kImage + kBytes;
  static constexpr unsigned kControl = kTable + Shape::kVolume * (sizeof(uint2) + sizeof(unsigned));
  static constexpr unsigned kFixed = kControl + plan::CarryBlock::kControlBytes;

  template <int Levels>
  __device__ static void bind(carry::blackwell::CarryPrefix& arena, unsigned rank, unsigned x) {
    const auto slot = arena.mapping.template target<Levels>(x, rank);
    const carry::Rectangle order{arena.scan.leading_lines, arena.scan.height};
    const auto y = order.place(slot.leaf);
    const auto base = ops::smem_addr(&arena);
    auto v = base + kImage + sizeof(uint4) * Base::value(y);
    auto m = base + kMass + sizeof(float) * y;
    unsigned ready = 0;
    if (arena.publication.group > 1) {
      const unsigned peer = arena.publication.first_peer + slot.peer;
      v = ops::peer_addr(v, peer);
      m = ops::peer_addr(m, peer);
      ready = ops::peer_addr(ops::smem_addr(&arena.publication.image.ready), peer);
    }
    ops::store_shared_u32(base + kTable + 8 * x, v);
    ops::store_shared_u32(base + kTable + 8 * x + 4, ready);
    ops::store_shared_u32(base + kTable + 8 * Shape::kVolume + 4 * x, m);
  }

  __device__ static void publish_mass(ops::SmemAddr table, unsigned index, ops::SmemAddr addr,
                                      unsigned bits, bool remote, bool live) {
    if (remote) {
      const auto ready = ops::load_shared_u32_if(table + index * 8 + 4, true);
      if (live) ops::send_peer_word(addr, bits, ready);
    } else {
      ops::store_shared_u32_if(addr, bits, live);
    }
  }
};

}  // namespace fsla::carry_backward_read::blackwell
