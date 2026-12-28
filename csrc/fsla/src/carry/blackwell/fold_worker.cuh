// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Tile projection, routing transfers, BF16 expansion and value transpose for one fold bank.
#pragma once

#include <cuda.h>

#include "carry/blackwell/fold.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/mma.cuh"
#include "common/atoms/warp.cuh"
#include "plan/carry_plan.h"

namespace fsla::carry::blackwell {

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
    return read ? plan::CarryBlock::kQuarter : InstructionBatch::kPacket;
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

struct FoldInputs {
  DigitMaps maps;
  const std::uint16_t* values;
  const float* products;
  unsigned heads, channels, reciprocal, value_stride;

  void set_shape(unsigned writers, unsigned width) {
    heads = writers;
    channels = width;
    value_stride = 2 * width;
    reciprocal = UINT32_MAX / writers;
  }
};

struct FoldTiles {
  //: FIXED by four state banks, eight metadata columns and the tensor allocation.
  static constexpr unsigned kColumns = 512, kState = 256, kInput = 264;
  static constexpr unsigned kPort = 2 * 8 * plan::CarryBlock::kReadBatch;
  static constexpr unsigned kPartial = kInput + plan::CarryBlock::kTeams * kPort;

  __host__ __device__ static constexpr unsigned mass_column(unsigned stream) {
    return kColumns - 8 * (stream + 1);
  }

  __host__ __device__ static constexpr unsigned fold_input(unsigned team, unsigned slot) {
    return kInput + kPort * team + 8 * slot;
  }

  __host__ __device__ static constexpr unsigned read_input(unsigned team, unsigned slot) {
    return kInput + kPort * team + 16 * slot;
  }

  __host__ __device__ static constexpr unsigned partial_column(unsigned team, unsigned share) {
    return kPartial + (share + plan::CarryLayout::kDen) * team;
  }

  static constexpr unsigned kSelectors =
      plan::CarryBlock::kFixedBytes - plan::CarryBlock::kControlBytes;

  __host__ __device__ static constexpr unsigned octets(unsigned width, unsigned split) {
    return (width < split ? width : split) / 8;
  }

  //: Rotate whole 16-byte vectors, preserving the order of both octets.
  __host__ __device__ static constexpr unsigned rotation(unsigned k, unsigned octets) {
    const unsigned pair = k ^ (k >> 1);
    return 16 * (pair & ((octets - 1) >> 1));
  }

  __host__ __device__ static constexpr unsigned line(unsigned leaf, unsigned k, unsigned rank) {
    const unsigned side = (rank & 1) ^ ((k >> 2) & 1);
    return 32 * (leaf / 8) + 4 * (k / 2) + 2 * side + (k & 1);
  }

  __device__ static void clear(unsigned base, unsigned team, unsigned rank) {
    const unsigned row = base + (rank << 21);
    ops::TensorWords8 zero{};
    static_for<8>([&](auto i) { ops::write_tensor_words({row + 64 * team + 8 * i}, zero); });
    ops::write_tensor_words({row + mass_column(team)}, zero);
    if (!team) {
      ops::TensorWords8 metadata;
      static_for<8>([&](auto i) { metadata.values[i] = rank & 1 ? 0x44ee44eeu : 0xee44ee44u; });
      ops::write_tensor_words({row + kState}, metadata);
    }
    ops::tensor_writes_done();
    ops::before_tensor_handoff();
  }
};

struct FoldPacket {
  unsigned pair, first, count;

  //: The largest ID is 4095, so advancing the low half cannot carry into the high half.
  __host__ __device__ static constexpr unsigned consecutive(unsigned packet, unsigned lane) {
    const unsigned even = packet * InstructionBatch::kPacket + 2 * (lane >> 2);
    return even * ((1u << 16) + 1) + (1u << 16);
  }

  __host__ __device__ static constexpr unsigned advance(unsigned initial, unsigned repeat) {
    constexpr unsigned step = InstructionBatch::kPacket;
    return initial + (step | (step << 16)) * repeat;
  }

  __host__ __device__ static constexpr unsigned position(unsigned k) {
    return 2 * (k & 7) + (k >> 3);
  }

  __host__ __device__ static constexpr unsigned owner(unsigned k) { return 4 * (k & 7) + (k >> 3); }
};

//: A two-rank bank can divide explicit tokens instead of its leaf interval.
//: The two channel fragments still consume both IDs from every adjacent pair.
struct FoldPartition {
  unsigned paired, side;

  __host__ __device__ static constexpr FoldPartition of(unsigned banks, unsigned part,
                                                        bool identity) {
    const unsigned pair = banks == 2 && !identity;
    return {pair, pair ? part : 0};
  }

  __host__ __device__ constexpr unsigned rows(unsigned count) const {
    return (count + paired - side) >> paired;
  }

  //: Spread coefficient rows across banks without changing value or
  //: scale ownership. A group of eight lanes still covers every low K.
  __host__ __device__ static constexpr unsigned expand_lane(unsigned lane, unsigned width,
                                                            unsigned split) {
    const auto size = width < split ? width : split;
    const auto mix = size == 16 || size == 32 ? (lane & 4u) << 1 : 0;
    return lane ^ ((lane & 6u) << 2) ^ mix;
  }

  __host__ __device__ constexpr unsigned k(unsigned lane) const {
    return paired ? 8 * side + (lane & 7) : lane & 15;
  }

  __host__ __device__ constexpr unsigned row(unsigned lane) const {
    return paired ? lane & 7 : FoldPacket::position(k(lane));
  }

  __host__ __device__ constexpr unsigned leaf(unsigned lane, unsigned span, unsigned split) const {
    return (paired && (lane & 8) ? span : 0) + (span >= 16 && lane >= 16 ? split : 0);
  }

  __host__ __device__ constexpr bool supplies(unsigned lane) const {
    return (lane & 3) < 2 && (!paired || (lane & 1) == side);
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

//: One physical tensor map and raw address per product level. Only the
//: last level can need a wider gather stride. Each new band supplies X.
template <int Levels>
struct DigitTransfer {
  const CUtensorMap* handle[Levels];
  unsigned raw[Levels], leading_stride, group_bytes;

  __host__ __device__ static constexpr unsigned group_stride(unsigned bytes) {
    return 4 * (bytes < 32 ? 32 : bytes);
  }

  __host__ __device__ static constexpr unsigned groups_for(unsigned count) {
    return (count + 3) >> 2;
  }

  template <unsigned Rows>
  __device__ void bind(const DigitProjection<Levels, Rows>& projection, const DigitMaps& maps,
                       bool identity) {
    const auto* table = ops::pin_address(maps.slots);
    group_bytes = ops::taken_here(4 * projection.bytes);
    static_for<Levels>([&](auto i) {
      const auto& src = projection.source[i];
      const auto index = ops::taken_here(src.gather + unsigned(identity) * DigitMaps::kWidths);
      handle[i] = ops::pin_address(table + index);
      raw[i] = ops::taken_here(src.raw);
      if constexpr (i == Levels - 1)
        leading_stride = ops::taken_here(group_stride(src.panel.bytes));
    });
  }

  //: @region digit_transfer
  __device__ void start(const unsigned (&x)[Levels], unsigned count, bool identity, unsigned first,
                        ops::SmemAddr coordinates, ops::SmemAddr bar) const {
    const auto groups = groups_for(count);
    ops::mbar_expect_bytes(bar, {groups * group_bytes});
    if (identity) {
      static_for<Levels>([&](auto i) { ops::stage_box_2d(raw[i], handle[i], x[i], first, bar); });
    } else {
#pragma unroll 1
      for (unsigned g = 0; g < groups; ++g) {
        const auto j = ops::taken_here(g);
        const auto ids = ops::load_shared_v4(coordinates + 16 * j);
        static_for<Levels>([&](auto i) {
          const auto stride = i == Levels - 1 ? leading_stride : group_stride(16);
          ops::stage_four_rows(raw[i] + j * stride, handle[i], x[i] & 255u, ids, bar);
        });
      }
    }
  }
};

struct ByteOctet {
  uint2 a, b;

  __device__ static ByteOctet raw(uint2 word) {
    return {ops::byte_pairs(word.x), ops::byte_pairs(word.y)};
  }

  __device__ static ByteOctet exact(uint2 word) {
    const auto convert = [](unsigned v) {
      constexpr unsigned restore = 0x42804280u;
      const auto x = ops::scaled_byte_pairs(v);
      return make_uint2(ops::mul_bf16x2(x.x, restore), ops::mul_bf16x2(x.y, restore));
    };
    return {convert(word.x), convert(word.y)};
  }

  __device__ uint4 scale(unsigned f) const {
    return {ops::mul_bf16x2(a.x, f), ops::mul_bf16x2(a.y, f), ops::mul_bf16x2(b.x, f),
            ops::mul_bf16x2(b.y, f)};
  }
};

//: A power-of-two range starts at a subtree boundary. Refresh only
//: those FP32 products whose faster digits have wrapped. Position zero
//: seeds every ancestor, even for ranges starting inside a larger tile.
template <int Levels>
struct DigitPrefix {
  static constexpr int kParents = Levels > 2 ? Levels - 2 : 0;
  unsigned mask[kParents ? kParents : 1];
  float partial[kParents ? kParents : 1];

  template <class Sources>
  __host__ __device__ void bind(const Sources& src) {
    static_for<kParents>([&](auto i) { mask[i] = (1u << src[i].shift) - 1; });
  }

  template <int Count, class Digit>
  __host__ __device__ float parent(unsigned offset, float seed, const Digit& digit) {
    if constexpr (Count == 0)
      return seed;
    else {
      constexpr int i = Count - 1;
      if (!(offset & mask[i])) partial[i] = parent<i>(offset, seed, digit) * digit(i);
      return partial[i];
    }
  }

  template <class Digit>
  __host__ __device__ float product(unsigned offset, float seed, const Digit& digit) {
    if constexpr (Levels == 1)
      return seed;
    else
      return parent<kParents>(offset, seed, digit) * digit(Levels - 2);
  }
};

//: Bind the lane's physical K and the rank's digit origins once. Compress the
//: outside products from the slowest varying digit to the fastest.
template <int Levels, unsigned Share>
struct Expansion {
  //: A rank's largest leading vector is the same split that carry_route
  //: assigns at the largest fragment supported by the channel share.
  static constexpr unsigned kMaxSpan =
      plan::CarryBlock::kMaxFragment / plan::CarryShapeLayout<Share>::kParts;
  static constexpr unsigned kVectors = plan::fold_split(kMaxSpan) / 16;

  struct Outside {
    unsigned base, shift, mask;

    //: Pack the byte indices for eight consecutive tuples in nibbles.
    //: Each projection is aligned to its extent within its containing octet.
    __host__ __device__ constexpr unsigned selectors(unsigned bits) const {
      const unsigned sequence = 0x76543210u >> (shift - bits);
      return (sequence & (0x11111111u * mask)) + 0x11111111u * (base & 7);
    }
  };

  unsigned leading = 0;
  Outside other[Levels > 1 ? Levels - 1 : 1]{};

  //: Transfer already owns every landing address. All outside rows
  //: have the same pitch and gather gap, independent of the leading width.
  __host__ __device__ void bind(const DigitLayout& layout, const DigitTransfer<Levels>& transfer,
                                unsigned digits, unsigned position, bool identity) {
    const unsigned gap = identity ? 0 : (position & ~3u) * 16;
    static_for<Levels>([&](auto i) {
      const auto shape = layout.axes[i];
      const auto origin = transfer.raw[i] + ((digits >> (8 * i)) & 15);
      if constexpr (i == Levels - 1) {
        const auto width = shape >> 24;
        leading = origin + position * width + (width < 32 ? gap : 0);
      } else
        other[i] = {origin + position * 16 + gap, (shape >> 7) & 15, shape & 127};
    });
  }

  //: Every outside projection fits within one aligned octet. Its first
  //: byte can be displaced by a sub-line origin or the rank's leaf cut.
  struct Captured {
    uint2 first, second;
    uint4 more[kVectors - 1];
    uint2 digits[Levels > 1 ? Levels - 1 : 1];
  };

  static constexpr unsigned pitch = 2 * plan::CarryBlock::kPacket * sizeof(std::uint16_t);
  unsigned octets, step, dst, rotation;
  unsigned picks[Levels > 1 ? Levels - 1 : 1];

  __device__ void place(const plan::CarryRoute& route, unsigned lead_mask, unsigned k,
                        unsigned leaf, unsigned rank, unsigned target) {
    octets = ops::warp_uniform(FoldTiles::octets(lead_mask + 1, route.split));
    step = lead_mask + 1;
    rotation = FoldTiles::rotation(k, octets);
    dst = ops::taken_here(target + 16 * FoldTiles::line(leaf, k, rank));
    leading = ops::taken_here(leading + (leaf & lead_mask) + rotation);
    static_for<Levels - 1>([&](auto i) {
      auto& src = other[i];
      src.base = ops::taken_here(src.base + ((leaf >> src.shift) & src.mask));
      picks[i] = ops::taken_here(src.selectors(ops::last_set(step)));
      src.base = ops::taken_here(src.base & ~7u);
    });
  }

  //: Capture and publication use the same run-invariant octet count.
  //: A masked load supplies zero. An absent vector is never read.
  __device__ void capture(Captured& raw, bool live) const {
    static_for<Levels - 1>(
        [&](auto i) { raw.digits[i] = ops::load_shared_u64_if(other[i].base, live); });
    if (octets == 1) {
      raw.first = ops::load_shared_u64_if(leading, live);
      raw.second = {};
    } else {
      const auto vector = ops::snapshot_shared_if(leading, live);
      raw.first = {vector.x, vector.y};
      raw.second = {vector.z, vector.w};
    }
    if (octets > 2) raw.more[0] = ops::snapshot_shared_if(leading ^ 16u, live);
    if (octets > 4) {
      static_for<kVectors - 2>([&](auto i) {
        raw.more[i + 1] = ops::snapshot_shared_if(leading ^ (16u * (i + 2)), live);
      });
    }
  }

  __device__ unsigned factor(const Captured& raw, unsigned tuple, unsigned leaf, float seed,
                             DigitPrefix<Levels>& prefix) const {
    const auto f = prefix.product(leaf, seed, [&](auto i) {
      const auto x = raw.digits[i];
      return static_cast<float>(ops::prmt(x.x, x.y, picks[i] >> (tuple * 4)) & 255);
    });
    return ops::pack_bf16x2(f, f);
  }

  //: The run fixes the width. Define optional octets once and refresh
  //: every one that this packet publishes, including on empty ranks.
  ByteOctet second{}, third{}, fourth{};

  //: @region fold_expansion
  __device__ void publish(const Captured& raw, unsigned n, float product, unsigned delta,
                          bool store) {
    DigitPrefix<Levels> prefix{};
    prefix.bind(other);
    const auto a = ByteOctet::exact(raw.first);
    if (octets > 1) second = ByteOctet::exact(raw.second);
    if (octets > 2) {
      const auto x = raw.more[0];
      third = ByteOctet::exact({x.x, x.y});
      fourth = ByteOctet::exact({x.z, x.w});
    }
    unsigned leaf = 0, j = 0, tuple = 0;
#pragma unroll 1
    do {
      const unsigned f = factor(raw, tuple++, leaf, product, prefix);
      const unsigned panel = dst + delta + pitch * leaf;
      const unsigned base = panel + pitch * rotation;
      ops::store_shared_u128_if(base, a.scale(f), store);
      if (octets > 1) ops::store_shared_u128_if(base + pitch * 8, second.scale(f), true);
      if (octets > 2) {
        ops::store_shared_u128_if(panel + pitch * (rotation ^ 16), third.scale(f), true);
        ops::store_shared_u128_if(panel + pitch * ((rotation ^ 16) + 8), fourth.scale(f), true);
      }
      if (octets > 4) {
        static_for<kVectors - 2>([&](auto i) {
          const auto v = raw.more[i + 1];
          const unsigned dest = panel + pitch * (rotation ^ (16 * (i + 2)));
          ops::store_shared_u128_if(dest, ByteOctet::exact({v.x, v.y}).scale(f), true);
          ops::store_shared_u128_if(dest + pitch * 8, ByteOctet::exact({v.z, v.w}).scale(f), true);
        });
      }
      leaf += step;
      j += octets;
    } while (j < n / 16);
  }
};

//: An out-of-packet ordinal disables that load for every repeat. Scale ownership
//: depends only on the token, including lanes whose channel vector is padded.
struct FoldLane {
  unsigned column, value, scale;

  __host__ __device__ static constexpr FoldLane at(unsigned lane, unsigned slice, unsigned width) {
    const auto column = slice * 32 + (lane & 3) * 8;
    constexpr unsigned inactive = InstructionBatch::kPacket;
    return {column < width ? column : 0, column < width ? 2 * (lane >> 2) : inactive,
            (lane & 3) < 2 ? (lane + 1) >> 1 : inactive};
  }
};

struct FoldValues {
  uint4 low, high;
  float product;
  unsigned coordinate;

  struct Rows {
    const std::uint16_t* base;
    const unsigned* products;
    unsigned first, heads, stride;
    unsigned value, scale;

    __device__ static Rows bind(const FoldInputs& in, unsigned lane, unsigned slice, unsigned row) {
      const auto slot = FoldLane::at(lane, slice, in.channels);
      return {ops::pin_address(in.values + slot.column),
              ops::pin_address(reinterpret_cast<const unsigned*>(in.products)),
              row,
              static_cast<unsigned>(ops::warp_uniform(in.heads)),
              static_cast<unsigned>(ops::warp_uniform(in.value_stride)),
              ops::taken_here(slot.value),
              ops::taken_here(slot.scale)};
    }
  };

  //: @region fold_values
  __device__ static FoldValues fetch(const Rows& rows, FoldPacket packet, unsigned origin,
                                     unsigned supplier) {
    const unsigned even = packet.pair & 65535, odd = packet.pair >> 16;
    const auto address = [&](unsigned id) {
      return ops::gather_wide_here(rows.base, rows.first + id * rows.heads, rows.stride);
    };

    const auto* a = address(even);
    const auto* b = address(odd);
    const bool live = supplier < packet.count;
    const unsigned id = (supplier & 1) ? odd : even;
    const auto offset = origin + id;
    const auto* scale =
        static_cast<const unsigned*>(ops::gather_wide_here(rows.products, offset, 4u));

    const unsigned product = ops::load_global_u32_if(scale, live, 0);
    const bool x = rows.value < packet.count;
    const bool y = rows.value + 1 < packet.count;
    const auto lo = ops::load_global_vector_if(a, x);
    const auto hi = ops::load_global_vector_if(b, y);
    return {lo, hi, __uint_as_float(product), PacketRows::coordinate(origin, id, live)};
  }

  __device__ void transpose() {
    low.x = ops::transpose_octet(low.x);
    low.y = ops::transpose_octet(low.y);
    high.x = ops::transpose_octet(high.x);
    high.y = ops::transpose_octet(high.y);
    low.z = ops::transpose_octet(low.z);
    low.w = ops::transpose_octet(low.w);
    high.z = ops::transpose_octet(high.z);
    high.w = ops::transpose_octet(high.w);
  }

  __device__ void publish(ops::TensorAddress address) const {
    const auto a = low, b = high;
    ops::write_tensor_half(address, {a.x, a.y, b.x, b.y});
    ops::write_tensor_half(address + (1u << 20), {a.z, a.w, b.z, b.w});
  }
};
}  // namespace fsla::carry::blackwell
