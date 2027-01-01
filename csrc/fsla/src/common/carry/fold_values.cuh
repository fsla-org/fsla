// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Gather token-major values and transpose their channels into a tensor operand.
#pragma once

#include "common/carry/fold_tiles.cuh"
#include "common/carry/projection.cuh"
#include "common/atoms/mma.cuh"
#include "common/atoms/math.cuh"

namespace fsla::carry {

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
              static_cast<unsigned>(ops::warp_uniform(in.heads)),
              static_cast<unsigned>(ops::warp_uniform(in.value_stride)),
              origin,
              ops::taken_here(slot.value),
              ops::taken_here(slot.scale)};
    }
  };

  //: @region fold_values
  template <class Product>
  __device__ static FoldValues fetch(const Rows& rows, FoldPacket packet, Product product_at) {
    const unsigned even = packet.pair & 65535, odd = packet.pair >> 16;
    const auto address = [&](unsigned id) {
      return ops::gather_wide_here(rows.base, rows.first + id * rows.heads, rows.stride);
    };

    const auto* a = address(even);
    const auto* b = address(odd);
    const bool live = rows.scale < packet.count;
    const unsigned id = (rows.scale & 1) ? odd : even;
    const auto offset = rows.origin + id;
    const auto product = product_at(rows.products, offset, live);
    const bool x = rows.value < packet.count;
    const bool y = rows.value + 1 < packet.count;
    const auto lo = ops::load_global_vector_if(a, x);
    const auto hi = ops::load_global_vector_if(b, y);
    return {lo, hi, product, PacketRows::coordinate(rows.origin, id, live)};
  }

  //: A reverse packet carries writer-major FP32 seeds. Keep the channel
  //: owner and the transpose identical to the BF16 forward path.
  template <class Product>
  __device__ static FoldValues seeds(const Rows& rows, FoldPacket packet, Product product_at,
                                     const float* dn, unsigned part) {
    const auto lane = ops::lane_index();
    const auto channels = rows.stride / 2;
    const auto slot = FoldLane::at(lane, part, channels);
    const auto even = packet.pair & 65535u;
    const auto odd = packet.pair >> 16;
    const auto id = (rows.scale & 1) ? odd : even;
    const bool live = rows.scale < packet.count;
    const auto product = product_at(rows.products, rows.origin + id, live);
    const auto load = [&](unsigned y, bool ok) {
      const auto* base = dn + std::uint64_t{rows.first + (ok ? y : 0)} * channels + slot.column;
      const auto a = ops::load_global_vector_if(base, ok);
      const auto b = ops::load_global_vector_if(base + 4, ok);
      return make_uint4(ops::pack_bf16x2(__uint_as_float(a.x), __uint_as_float(a.y)),
                        ops::pack_bf16x2(__uint_as_float(a.z), __uint_as_float(a.w)),
                        ops::pack_bf16x2(__uint_as_float(b.x), __uint_as_float(b.y)),
                        ops::pack_bf16x2(__uint_as_float(b.z), __uint_as_float(b.w)));
    };
    const auto lo = load(even, rows.value < packet.count);
    const auto hi = load(odd, rows.value + 1 < packet.count);
    return {lo, hi, product, PacketRows::coordinate(rows.origin, id, live)};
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

}  // namespace fsla::carry
