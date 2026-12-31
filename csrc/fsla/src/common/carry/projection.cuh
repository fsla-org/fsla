// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Digit maps and traversal coordinates for one side of a carry plan.
#pragma once

#include <cuda.h>

#include "common/carry/program.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"
#include "common/static_for.cuh"
#include "plan/carry_plan.h"

namespace fsla::carry {

struct DigitPanel {
  unsigned x, bytes, displacement;

  //: One aligned X panel per level. Select a 1-row gather map or a full
  //: 16/32-row rectangle. Byte offset within a sub-line remains local.
  __host__ __device__ static constexpr DigitPanel at(unsigned start, unsigned span) {
    unsigned bytes = span < plan::CarryLayout::kUnit ? plan::CarryLayout::kUnit : span;
    return {start & ~(bytes - 1), bytes, start & (bytes - 1)};
  }

  __host__ __device__ unsigned column() const {
#ifdef __CUDA_ARCH__
    return ops::last_set(bytes / plan::CarryLayout::kUnit);
#else
    return carry_width(bytes);
#endif
  }

  __host__ __device__ static constexpr unsigned carry_width(unsigned width) {
    return plan::carry_shift(width / plan::CarryLayout::kUnit);
  }
};

//: One table per side. All heads and terms share the same flattened Y axis.
struct DigitMaps {
  static constexpr unsigned kWidths = 1 + DigitPanel::carry_width(plan::CarryBlock::kMaxFragment);
  CUtensorMap slots[plan::kCarryMaxLevels * 2 * kWidths];

  __host__ __device__ static constexpr unsigned slot(unsigned level, unsigned width, bool box) {
    return (2 * level + unsigned(box)) * kWidths + width;
  }

  __host__ __device__ static constexpr unsigned height(bool read) {
    return read ? plan::CarryBlock::kReadRows / plan::CarryBlock::kStreamWarps
                : InstructionBatch::kPacket;
  }

  void encode(unsigned level, void* base, unsigned width, std::uint64_t rows, bool read);
};

struct PacketRows {
  //: The 32-bit signed negative coordinate gives zero fill without accessing a padded row.
  static constexpr unsigned kInactive = 1u << 31;

  __host__ __device__ static constexpr unsigned coordinate(unsigned first, unsigned id,
                                                           bool active) {
    return active ? first + id : kInactive;
  }
};

struct DigitSource {
  DigitPanel panel;
  unsigned mask, shift, gather;
  ops::SmemAddr raw;
};

//: Each axis packs a seven-bit mask, four shift bits, five map bits, a
//: 128-byte landing index and the full transfer width in the high byte.
struct DigitLayout {
  unsigned axes[plan::CarryLayout::kMaxLevels];
  unsigned bytes;
};

template <int Levels, unsigned Rows>
struct DigitProjection {
  DigitSource source[Levels];
  unsigned bytes, extents;

  template <class Box>
  __host__ __device__ static unsigned origin(const Box& box, unsigned offset, unsigned list) {
    unsigned digits = 0;
    static_for<Levels>([&](auto i) {
      const unsigned e = (box.extent_shift >> (8 * i)) & 255;
      const unsigned shift = (box.digit_shift >> (8 * i)) & 255;
      const unsigned x = (box.column(i, list) << e) + ((offset >> shift) & ((1u << e) - 1));
      digits |= x << (8 * i);
    });
    return box.ordered(digits);
  }

  template <class Box>
  __host__ __device__ void bind(const Box& box, unsigned n, unsigned digits, ops::SmemAddr start) {
    unsigned offset = 0;
    bytes = 0;
    extents = box.ordered(box.extent_shift);
    const auto shifts = box.ordered(box.digit_shift);
    static_for<Levels>([&](auto i) {
      constexpr unsigned at = 8 * i;
      const unsigned shift = (shifts >> at) & 255;
      const unsigned extent = (extents >> at) & 255;
      const unsigned mask = (1u << extent) - 1;
      const unsigned width = min(mask + 1, max(1u, n >> shift));
      const unsigned x = (digits >> at) & 255;
      const auto panel = DigitPanel::at(x, width);
      const unsigned map = DigitMaps::slot(box.axis(i), panel.column(), false);
      source[i] = {panel, width - 1, shift, map, start + offset};
      offset += Rows * max(32u, width);
      bytes += panel.bytes;
    });
  }

  template <class Box>
  __host__ __device__ static void prepare(DigitLayout& layout, const Box& box, unsigned span) {
    DigitProjection projection{};
    projection.bind(box, span, 0, 0);
    static_for<Levels>([&](auto i) {
      const auto& src = projection.source[i];
      layout.axes[i] = src.mask | (src.shift << 7) | (src.gather << 11) | (src.raw << 9)
                       | (src.panel.bytes << 24);
    });
    layout.bytes = projection.bytes;
  }

  __host__ __device__ void use(const DigitLayout& layout, ops::SmemAddr base, unsigned x) {
    bytes = layout.bytes;
    static_for<Levels>([&](auto i) {
      const auto a = layout.axes[i];
      const unsigned digit = (x >> (8 * i)) & 255;
      const auto gather = (a >> 11) & 31;
      source[i] = {{digit & ~15u, a >> 24, digit & 15},
                   a & 127,
                   (a >> 7) & 15,
                   gather,
                   base + ((a >> 9) & 0x7f80)};
    });
  }

  //: One projection per instruction. Only the origin within the tile moves.
  __host__ __device__ unsigned advance(unsigned level, unsigned offset) const {
    const unsigned exponent = (extents >> (8 * level)) & 255;
    return (offset >> source[level].shift) & ((1u << exponent) - 1);
  }
};

}  // namespace fsla::carry
