// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One 16 by 16 routing fragment per warp (docs/guides/blackwell/carry.md).
#pragma once

#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/queue.cuh"
#include "carry/blackwell/storage.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/tensor.cuh"

namespace fsla::carry::blackwell {

//: Within a listed tile only the low bits of a digit can select another supplied line.
struct Axis {
  unsigned shift, mask, base;

  __host__ __device__ constexpr unsigned offset(unsigned row) const {
    const unsigned d = (row >> shift) & mask;
    return base + (d & 15) + (d >> 4) * 256;
  }
};

template <int Depth>
struct Fragment {
  Axis axis[Depth];
  unsigned lines, span;

  __host__ __device__ static Fragment make(Box<Depth> box, const plan::CarryTraversal& side,
                                           Digits order) {
    Fragment result{};
    Digits bases = 0, masks = 0;
    result.span = 1;
    static_for<Depth>([&](auto i) {
      const unsigned n = side.extent[i];
      bases |= result.lines << (8 * i);
      masks |= (n - 1) << (8 * i);
      result.lines += n < 16 ? 1 : n >> 4;
      result.span *= n;
    });
    static_for<Depth>([&](auto j) {
      const int i = side.order[j];
      result.axis[j] = {digit(order, i), (digit(masks, i) | 15u) & digit(box.mask, i),
                        digit(bases, i) * 256 + (digit(box.origin, i) & 15)};
    });
    return result;
  }
};

//: Take the immutable slot fields once before entering the K loop.
struct Batch {
  unsigned tile, count, start, capacity, routing, scales;
  FrameExtent extent;
};

struct OperandStream {
  unsigned capacity, routing, scales;
};

template <class Bt, int Depth, int Share, bool Read>
struct Expand {
  using S = Storage<Bt, Depth, Share>;
  using T = Tensor<Share>;
  Fragment<Depth> map;
  unsigned rank, lane;
  ops::TensorAddress start;
  float unit;
  OperandStream first, second;

  __device__ static Expand open(const Arguments& args, Box<Depth> box, unsigned rank, unsigned lane,
                                unsigned base) {
    const auto& side = Read ? args.record->read : args.record->fold;
    const auto map = Fragment<Depth>::make(box, side, Read ? box.read : box.fold);
    const auto& plan = *args.record;
    const auto source = [&](int id) {
      const int index = Read ? kReader : id;
      const auto p = S::stream(plan.rings, plan.fold.lines, plan.read.lines, index);
      const unsigned size = Read ? plan.rings.reader_units : plan.rings.writer_units[id];
      return OperandStream{size, static_cast<unsigned>(p.routes), static_cast<unsigned>(p.scales)};
    };
    return {map,       rank,      lane,     {base + (rank << 21) + (Read ? T::kRead : T::kFold)},
            args.unit, source(0), source(1)};
  }

  __device__ Batch load(const plan::CarrySlot& slot, int stream) const {
    const auto word = slot.stripe[rank];
    const auto stripe = Stripe::unpack(word);
    const auto p = Read || stream == 0 ? first : second;
    return {stripe.row,
            stripe.count,
            stripe.start,
            p.capacity,
            p.routing,
            p.scales,
            FrameExtent::unpack(word)};
  }

  //: Padded M rows may still be fetched by an MMA. Define both halves before the first handoff.
  __device__ void initialize() const {
    static_for<kSteps>([&](auto i) { ops::write_tensor_octet(start + T::operand(i), {}); });
    ops::tensor_writes_done();
    ops::before_tensor_handoff();
    ops::warp_sync();
  }

  //: A fold lane needs four writers' factors. A reader lane needs two factors, one per row.
  __device__ uint4 weights(uint2 words, float factor) const {
    const auto a = ops::bytes_to_bf16(words.x);
    const auto b = ops::bytes_to_bf16(words.y);
    unsigned x, y, z, w;
    if constexpr (Read) {
      const float lo = ops::lane_broadcast(factor, lane / 4);
      const float hi = ops::lane_broadcast(factor, lane / 4 + 8);
      x = y = ops::pack_bf16x2(lo, lo);
      z = w = ops::pack_bf16x2(hi, hi);
    } else {
      const int k = 4 * (lane % 4);
      const auto f0 = ops::lane_broadcast(factor, k);
      const auto f1 = ops::lane_broadcast(factor, k + 1);
      const auto f2 = ops::lane_broadcast(factor, k + 2);
      const auto f3 = ops::lane_broadcast(factor, k + 3);
      x = z = ops::pack_bf16x2(f0, f1);
      y = w = ops::pack_bf16x2(f2, f3);
    }
    return {ops::mul_bf16x2(a.x, x), ops::mul_bf16x2(a.y, y), ops::mul_bf16x2(b.x, z),
            ops::mul_bf16x2(b.y, w)};
  }

  //: Hold both fragments' independent loads before multiplying any factors.
  struct Inputs {
    uint2 words;
    float scales[Depth];
    unsigned digits[Depth];
  };

  __device__ float factor(const Inputs& input) const {
    float f = unit;
    if constexpr (!Read) static_for<Depth>([&](auto i) { f *= input.scales[i]; });
    static_for<Depth - 1>([&](auto i) { f *= static_cast<float>(input.digits[i]); });
    return f;
  }

  struct Offsets {
    unsigned matrix;
    unsigned digit[Depth];
  };

  __device__ Offsets offsets(unsigned row) const {
    Offsets at{};
    at.matrix = map.axis[0].base + (row & map.axis[0].mask) * 16;
    static_for<Depth - 1>([&](auto i) { at.digit[i] = map.axis[i + 1].offset(row); });
    return at;
  }

  //: @region coefficients
  __device__ Inputs stripe(const Batch& input, Offsets at, unsigned position, ops::SmemAddr routes,
                           ops::SmemAddr scales) const {
    unsigned index = input.start + position;
    if (!Read && index >= input.capacity) index -= input.capacity;
    const auto src = routes + index * map.lines * 256;
    const auto plane = src + at.matrix;
    Inputs raw{};
    raw.words = Read ? ops::load_matrix_x2(plane) : ops::load_byte_matrix_transposed(plane);
    if constexpr (!Read) {
      constexpr int kScales = Depth <= 2 ? Depth : 4;
      const auto scale = scales + index * kScales * 64;
      static_for<Depth>([&](auto i) { raw.scales[i] = ops::load_shared_f32(scale + i * 64); });
    }
    static_for<Depth - 1>([&](auto i) { raw.digits[i] = ops::load_shared_u8(src + at.digit[i]); });
    return raw;
  }

  __device__ void fill(const Batch& input, unsigned first, unsigned position, unsigned half,
                       unsigned step, bool pair) const {
    const auto address = start + (half << 20) + T::operand(step);
    const auto row = first + (Read ? 0 : 16 * rank);
    const auto routes = S::payload(input.routing + (lane % 16) * 16);
    const auto scales = S::payload(input.scales + (lane % 16) * 4);
    const auto at = offsets(row);
    Inputs next{};
    if (pair)
      next = stripe(input, Read ? offsets(row + 16) : at, Read ? 0 : position + 1, routes, scales);
    const auto data = stripe(input, at, position, routes, scales);
    ops::write_tensor_stripe(address, weights(data.words, factor(data)));
    if (pair) ops::write_tensor_stripe(address + T::operand(1), weights(next.words, factor(next)));
  }
};

}  // namespace fsla::carry::blackwell
