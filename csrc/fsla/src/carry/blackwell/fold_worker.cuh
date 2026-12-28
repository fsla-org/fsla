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
    return read ? ReadStripe::kRows / plan::CarryBlock::kStreamWarps : InstructionBatch::kPacket;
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
  unsigned heads, channels, reciprocal;

  void set_shape(unsigned writers, unsigned width) {
    heads = writers;
    channels = width;
    reciprocal = UINT32_MAX / writers;
  }
};

struct FoldTiles {
  //: FIXED by four state banks, eight metadata columns and the tensor allocation.
  static constexpr unsigned kColumns = 512, kState = 256, kInput = 264;
  static constexpr unsigned kStage = 8 * plan::CarryBlock::kSchedulers;
  static constexpr unsigned kPartial = kInput + plan::CarryBlock::kReadBatch * kStage;
  static constexpr unsigned kOutput = plan::CarryBlock::kQuarter + plan::CarryLayout::kDen;
  static_assert(kPartial + plan::CarryBlock::kSchedulers * kOutput == kColumns - kStage + 8);

  __host__ __device__ static constexpr unsigned mass_column(unsigned team) {
    return kColumns - 8 * (team + 1);
  }

  __host__ __device__ static constexpr unsigned input_column(unsigned team, unsigned slot) {
    return kInput + 8 * team + kStage * slot;
  }

  __host__ __device__ static constexpr unsigned partial_column(unsigned team) {
    return kPartial + kOutput * team;
  }

  static constexpr unsigned kSelectors =
      plan::CarryBlock::kFixedBytes - plan::CarryBlock::kControlBytes;

  __host__ __device__ static constexpr unsigned octets(unsigned width, unsigned split) {
    return (width < split ? width : split) / 8;
  }

  __host__ __device__ static constexpr unsigned offset(unsigned j, unsigned k, unsigned length) {
    return 8 * ((j + k) & (length - 1));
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

struct DigitSource {
  DigitPanel panel;
  unsigned mask, shift, map;
  ops::SmemAddr raw;
};

template <int Levels, unsigned Rows>
struct DigitProjection {
  DigitSource source[Levels];
  unsigned leading, bytes, extents;

  template <class Box>
  __host__ __device__ void bind(const Box& box, unsigned n, unsigned offset_in_tile, unsigned list,
                                ops::SmemAddr start) {
    unsigned offset = 0;
    bytes = 0;
    extents = box.extent_shift;
    static_for<Levels>([&](auto i) {
      constexpr unsigned at = 8 * i;
      const unsigned shift = (box.digit_shift >> at) & 255;
      const unsigned extent = (box.extent_shift >> at) & 255;
      const unsigned mask = (1u << extent) - 1;
      const unsigned width = min(mask + 1, max(1u, n >> shift));
      const unsigned x = (box.column(i, list) << extent) + ((offset_in_tile >> shift) & mask);
      const auto panel = DigitPanel::at(x, width);
      const unsigned map = panel.column();
      source[i] = {panel, width - 1, shift, map, start + offset};
      if (!shift) leading = i;
      offset += Rows * max(32u, width);
      bytes += panel.bytes;
    });
  }

  //: One projection per instruction. Only the origin within the tile moves.
  __host__ __device__ unsigned advance(unsigned level, unsigned offset) const {
    const unsigned exponent = (extents >> (8 * level)) & 255;
    return (offset >> source[level].shift) & ((1u << exponent) - 1);
  }

  //: @region digit_transfer
  __device__ void start(const DigitMaps& maps, unsigned count, bool identity, unsigned first,
                        ops::SmemAddr coordinates, ops::SmemAddr bar, unsigned offset) const {
    const unsigned rows = (count + 3) & ~3u;
    ops::mbar_expect_bytes(bar, {rows * bytes});
    const auto* table = ops::pin_address(maps.slots);
    if (identity) {
      static_for<Levels>([&](auto i) {
        const auto& src = source[i];
        const auto index = ops::taken_here(DigitMaps::slot(i, src.map, true));
        ops::stage_box_2d(src.raw, table + index, src.panel.x + (advance(i, offset) & ~15u), first,
                          bar);
      });
    } else {
      const CUtensorMap* handle[Levels];
      unsigned dst[Levels];
      static_for<Levels>([&](auto i) {
        const unsigned index = ops::taken_here(DigitMaps::slot(i, source[i].map, false));
        handle[i] = table + index;
        dst[i] = ops::taken_here(source[i].raw);
      });
#pragma unroll 1
      for (unsigned group_index = 0; group_index < rows / 4; ++group_index) {
        const auto row = ops::taken_here(group_index * 4);
        const auto ids = ops::load_shared_v4(coordinates + 4 * row);
        static_for<Levels>([&](auto i) {
          const auto target = dst[i] + row * max(32u, source[i].panel.bytes);
          ops::stage_four_rows(target, handle[i], source[i].panel.x + (advance(i, offset) & ~15u),
                               ids, bar);
        });
      }
    }
  }
};

//: A fold run retains one map and one X coordinate per level. The row
//: count and Y coordinates are the only per-packet inputs.
template <int Levels>
struct FoldTransfer {
  const CUtensorMap* handle[Levels];
  unsigned raw[Levels], stride[Levels], x[Levels], group_bytes;

  __host__ __device__ static constexpr unsigned group_stride(unsigned bytes) {
    return 4 * (bytes < 32 ? 32 : bytes);
  }

  __host__ __device__ static constexpr unsigned groups_for(unsigned count) {
    return (count + 3) >> 2;
  }

  __device__ void bind(const DigitProjection<Levels, 16>& projection, const DigitMaps& maps,
                       bool identity) {
    const auto* table = ops::pin_address(maps.slots);
    group_bytes = ops::taken_here(4 * projection.bytes);
    static_for<Levels>([&](auto i) {
      const auto& src = projection.source[i];
      const auto index = ops::taken_here(DigitMaps::slot(i, src.map, identity));
      handle[i] = ops::pin_address(table + index);
      x[i] = ops::taken_here(src.panel.x);
      raw[i] = ops::taken_here(src.raw);
      stride[i] = ops::taken_here(group_stride(src.panel.bytes));
    });
  }

  //: @region digit_transfer
  __device__ void start(unsigned count, bool identity, unsigned first, ops::SmemAddr coordinates,
                        ops::SmemAddr bar) const {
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
          ops::stage_four_rows(raw[i] + j * stride[i], handle[i], x[i] & 255u, ids, bar);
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

//: Bind the lane's physical K and the rank's digit origins once. Compress the
//: outside levels in declared order, preserving the FP32 multiplication order.
template <int Levels>
struct Expansion {
  struct Outside {
    unsigned base, shift, mask;
  };

  unsigned leading = 0;
  Outside other[Levels > 1 ? Levels - 1 : 1]{};

  __device__ void bind(const DigitProjection<Levels, 16>& data, unsigned position, bool identity) {
    unsigned base[Levels];
    static_for<Levels>([&](auto i) {
      const auto& src = data.source[i];
      base[i] = src.raw + src.panel.bytes * position + src.panel.displacement
                + (identity || src.panel.bytes >= 32 ? 0 : (position & ~3u) * 16);
      if (i == data.leading) leading = base[i];
    });
    if constexpr (Levels > 1) {
      static_for<Levels - 1>([&](auto i) {
        const bool move = i >= data.leading;
        other[i] = {move ? base[i + 1] : base[i],
                    move ? data.source[i + 1].shift : data.source[i].shift,
                    move ? data.source[i + 1].mask : data.source[i].mask};
      });
    }
  }

  __device__ unsigned factor(unsigned leaf, float product, bool live) const {
    unsigned digit[Levels];
    if constexpr (Levels > 1)
      static_for<Levels - 1>([&](auto i) {
        const auto& src = other[i];
        digit[i] = ops::load_shared_byte_if(src.base + ((leaf >> src.shift) & src.mask), live);
      });
    if constexpr (Levels > 1)
      static_for<Levels - 1>([&](auto i) { product *= static_cast<float>(digit[i]); });
    return ops::pack_bf16x2(product, product);
  }

  unsigned octets, step, panel, rotation, dst0, dst1, src0, src1;

  __device__ void place(unsigned split, unsigned lead_mask, unsigned k, unsigned half,
                        unsigned rank, unsigned target) {
    octets = FoldTiles::octets(lead_mask + 1, split);
    rotation = k;
    step = lead_mask + 1;
    panel = ops::taken_here(target + 16 * FoldTiles::line(half * split, k, rank));
    leading = ops::taken_here(leading + ((half * split) & lead_mask));
    const unsigned first = FoldTiles::offset(0, k, octets),
                   second = FoldTiles::offset(1, k, octets);
    dst0 = ops::taken_here(panel + 64 * first);
    dst1 = ops::taken_here(panel + 64 * second);
    src0 = ops::taken_here(leading + first);
    src1 = ops::taken_here(leading + second);
    static_for<Levels - 1>([&](auto i) {
      auto& src = other[i];
      src.base = ops::taken_here(src.base + (((half * split) >> src.shift) & src.mask));
    });
  }

  struct Captured {
    ByteOctet a, b;
    unsigned factor, leaf;
  };

  //: @region fold_expansion
  __device__ Captured capture(unsigned n, float product, bool live) const {
    const auto offset = [&](unsigned j) { return FoldTiles::offset(j, rotation, octets); };

    const auto load = [&](unsigned j) {
      return ByteOctet::exact(ops::load_shared_u64_if(leading + offset(j), live));
    };
    const auto a0 = ops::load_shared_u64_if(src0, live);
    unsigned f = factor(0, product, live);
    const auto a = ByteOctet::exact(a0);
    ByteOctet b{};
    if (octets > 1) b = ByteOctet::exact(ops::load_shared_u64_if(src1, live));
    unsigned leaf = 0, j = 0;
#pragma unroll 1
    for (;;) {
#pragma unroll 1
      for (unsigned col = 2; col < octets; ++col) {
        const auto dest = panel + 64 * (leaf + offset(col));
        ops::store_shared_u128_if(dest, load(col).scale(f), true);
      }
      j += octets;
      if (j >= n / 16) break;
      publish({a, b, f, leaf});
      leaf += step;
      f = factor(leaf, product, live);
    }
    return {a, b, f, leaf};
  }

  __device__ void publish(Captured v) const {
    const auto& [a, b, f, leaf] = v;
    ops::store_shared_u128_if(dst0 + 64 * leaf, a.scale(f), true);
    if (octets > 1) ops::store_shared_u128_if(dst1 + 64 * leaf, b.scale(f), true);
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
    unsigned first, heads, stride, origin;
    unsigned value, scale;

    __device__ static Rows bind(const FoldInputs& in, unsigned lane, unsigned slice,
                                unsigned origin, unsigned row) {
      const auto slot = FoldLane::at(lane, slice, in.channels);
      return {ops::pin_address(in.values + slot.column),
              ops::pin_address(reinterpret_cast<const unsigned*>(in.products)),
              row,
              ops::taken_here(in.heads),
              ops::taken_here(2 * in.channels),
              origin,
              ops::taken_here(slot.value),
              ops::taken_here(slot.scale)};
    }
  };

  //: @region fold_values
  __device__ static FoldValues fetch(const Rows& rows, FoldPacket packet) {
    const unsigned even = packet.pair & 65535, odd = packet.pair >> 16;
    const auto get = [&](unsigned id, unsigned at) {
      const bool live = at < packet.count;
      const auto* p = ops::gather_wide_here(rows.base, rows.first + id * rows.heads, rows.stride);
      return ops::load_global_vector_if(p, live);
    };
    const bool live = rows.scale < packet.count;
    const unsigned id = (rows.scale & 1) ? odd : even;
    const auto offset = rows.origin + id;
    const auto* scale =
        static_cast<const unsigned*>(ops::gather_wide_here(rows.products, offset, 4u));
    const unsigned product = ops::load_global_u32_if(scale, live, 0);
    const auto lo = get(even, rows.value);
    const auto hi = get(odd, rows.value + 1);
    return {lo, hi, __uint_as_float(product), PacketRows::coordinate(rows.origin, id, live)};
  }

  //: Retire this bank before issuing the next loads into its registers.
  __device__ FoldValues take() const {
    const auto vector = [](uint4 v) {
      return make_uint4(ops::taken_here(v.x), ops::taken_here(v.y), ops::taken_here(v.z),
                        ops::taken_here(v.w));
    };
    return {vector(low), vector(high), __uint_as_float(ops::taken_here(__float_as_uint(product))),
            coordinate};
  }

  __device__ void transpose() {
    const auto move = [](uint4 v) {
      return make_uint4(ops::transpose_octet(v.x), ops::transpose_octet(v.y),
                        ops::transpose_octet(v.z), ops::transpose_octet(v.w));
    };
    low = move(low);
    high = move(high);
  }

  __device__ void publish(ops::TensorAddress address) const {
    const auto a = low, b = high;
    ops::write_tensor_half(address, {a.x, a.y, b.x, b.y});
    ops::write_tensor_half(address + (1u << 20), {a.z, a.w, b.z, b.w});
  }
};
}  // namespace fsla::carry::blackwell
