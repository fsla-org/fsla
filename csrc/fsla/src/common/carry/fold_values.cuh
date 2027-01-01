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

  //: Reverse deposits transpose the same BF16 vectors after converting FP32 seeds.
  __device__ static uint4 seed(uint4 a, uint4 b) {
    return make_uint4(ops::pack_bf16x2(__uint_as_float(a.x), __uint_as_float(a.y)),
                      ops::pack_bf16x2(__uint_as_float(a.z), __uint_as_float(a.w)),
                      ops::pack_bf16x2(__uint_as_float(b.x), __uint_as_float(b.y)),
                      ops::pack_bf16x2(__uint_as_float(b.z), __uint_as_float(b.w)));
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
