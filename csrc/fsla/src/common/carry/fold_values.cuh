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
  __device__ static FoldValues fetch(const Rows& rows, FoldPacket packet) {
    const unsigned even = packet.pair & 65535, odd = packet.pair >> 16;
    const auto address = [&](unsigned id) {
      return ops::gather_wide_here(rows.base, rows.first + id * rows.heads, rows.stride);
    };

    const auto* a = address(even);
    const auto* b = address(odd);
    const bool live = rows.scale < packet.count;
    const unsigned id = (rows.scale & 1) ? odd : even;
    const auto offset = rows.origin + id;
    const auto* scale =
        static_cast<const unsigned*>(ops::gather_wide_here(rows.products, offset, 4u));

    const unsigned product = ops::load_global_u32_if(scale, live, 0);
    const bool x = rows.value < packet.count;
    const bool y = rows.value + 1 < packet.count;
    const auto lo = ops::load_global_vector_if(a, x);
    const auto hi = ops::load_global_vector_if(b, y);
    return {lo, hi, __uint_as_float(product), PacketRows::coordinate(rows.origin, id, live)};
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
