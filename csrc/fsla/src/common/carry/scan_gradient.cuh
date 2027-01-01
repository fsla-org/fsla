// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A lane differentiates a rectangle for one token. Support is independent of its stored byte.
#pragma once

#include "common/carry/scan_inputs.cuh"
#include "common/atoms/reduce.cuh"
#include "common/atoms/tensor.cuh"
#include "common/carry/read_band.cuh"
#include "common/carry/packet.cuh"

namespace fsla::carry::pullback {

struct Target {
  float* base;
  unsigned bits;

  __device__ static Target of(const Inputs& args, unsigned axis, unsigned term, unsigned digit,
                              unsigned source, unsigned writer, bool live) {
    const unsigned width = args.widths[axis];
    const auto* plane = args.support[term][axis];
    const unsigned low = digit & 15u;
    const auto available = min(16u, args.digits[axis] - min(digit, args.digits[axis]));
    unsigned bits = (1u << available) - 1;
    if (ops::lane_all(plane != nullptr)) {
      const auto word = std::uint64_t{writer >> 5} * width + (digit & ~15u) + (writer & 15);
      const unsigned mask = ops::load_global_u32_if(plane + word, live, 0);
      bits &= mask >> ((writer & 16) + low);
    }
    auto* base = args.gradient[axis] + std::uint64_t{source} * width + digit;
    return {base, live ? bits : 0u};
  }

  __device__ void add(unsigned index, float value) const {
    ops::red_global_add_f32_if(base + index, value, (bits >> index) & 1u);
  }

  template <unsigned Count>
  __device__ void vector(const float (&values)[Count]) const {
    const bool full = ops::lane_all(bits == (1u << Count) - 1);
    static_for<Count / 4>([&](auto i) {
      constexpr unsigned start = 4 * i;
      if (full) {
        ops::red_global_add_v4_f32(base + start, values[start], values[start + 1],
                                   values[start + 2], values[start + 3]);
      } else {
        ops::red_global_add_masked4(base + start, (bits >> start) & 15, values[start],
                                    values[start + 1], values[start + 2], values[start + 3]);
      }
    });
  }
};

//: A batch covers one, two or four secondary columns. Keep the newest
//: value in the last register so short batches need no indexed storage.
struct Secondary {
  float values[4]{};

  __device__ void push(float value) {
    static_for<3>([&](auto i) { values[i] = values[i + 1]; });
    values[3] = value;
  }

  __device__ void drain(Target dst, unsigned column, unsigned count) const {
    const unsigned mask = (dst.bits >> column) & ((1u << count) - 1);
    const float packed[4] = {count == 4   ? values[0]
                             : count == 2 ? values[2]
                                          : values[3],
                             count == 4 ? values[1] : values[3], values[2], values[3]};
    Target{dst.base + column, mask}.vector(packed);
  }
};

template <int Depth, bool Reverse>
struct Gradient {
  static constexpr int kLine = plan::CarryBlock::kPacket;
  static constexpr int kLeading = Depth - 1;
  static constexpr int kOther = Depth > 2 ? Depth - 2 : 1;

  float leading[kLine];
  float factors[kLine];
  uint4 digits;
  float scale, product, secondary_scale;
  ops::SmemAddr secondary;
  float other[kOther], total;
  unsigned start;

  __device__ void bind(const float (&weights)[Depth], unsigned origin, ops::SmemAddr row) {
    start = origin;
    static_for<kLine>([&](auto j) { leading[j] = 0; });
    constexpr unsigned stride = 32 * ops::kBallotLanes;
    if constexpr (Reverse || Depth > 1) {
      digits = ops::load_shared_v4(row + kLeading * stride);
      scale = weights[kLeading] * (1.0f / 255);
      if constexpr (!Reverse) {
        static_for<kLine>([&](auto i) { factors[i] = factor(i); });
      }
    }
    if constexpr (Depth > 1) {
      secondary_scale = weights[kLeading - 1] * (1.0f / 255);
      secondary = row + (kLeading - 1) * stride + ((origin >> (8 * (kLeading - 1))) & 15);
      product = 1;
      total = 0;
      static_for<Depth - 2>([&](auto j) {
        const auto offset = (origin >> (8 * j)) & 15;
        const auto high = ops::load_shared_u8(row + j * stride + offset);
        other[j] = float(high) * (weights[j] * (1.0f / 255));
        product *= other[j];
      });
    }
  }

  __device__ float factor(unsigned i) const {
    const auto byte = (carry::member(digits, i / 4) >> (8 * (i % 4))) & 255;
    return float(byte) * scale;
  }

  //: Capture all sixteen columns together. Four dot chains use the dequantized leading digits.
  __device__ float line(unsigned tensor, ops::SmemAddr mass, float dd, unsigned column,
                        ops::TensorWords8& writer) {
    float dot[4]{};
    float b = 1, multiplier = 1;
    if constexpr (Depth > 1) {
      b = float(ops::load_shared_u8(secondary + column)) * secondary_scale;
      multiplier = product * b;
    }
    const auto values = ops::read_tensor_run({tensor});
    if constexpr (Reverse) {
      static_for<8>([&](auto i) {
        const auto pair = carry::member(digits, i / 2) >> ((i % 2) * 16);
        const auto f = scale * multiplier;
        writer.values[i] = ops::pack_bf16x2(float(pair & 255) * f, float((pair >> 8) & 255) * f);
      });
    }
    static_for<4>([&](auto part) {
      const auto scalar = ops::load_shared_v4(mass + 16 * part);
      if constexpr (part == 0) ops::tensor_reads_done();
      static_for<4>([&](auto i) {
        constexpr unsigned n = part * 4 + i;
        const float z = fmaf(dd, __uint_as_float(carry::member(scalar, i)), values.values[n]);
        leading[n] = fmaf(z, multiplier, leading[n]);
        if constexpr (Depth > 1) {
          const float weight = Reverse ? factor(n) : factors[n];
          dot[i % 4] = fmaf(z, weight, dot[i % 4]);
        }
      });
    });
    if constexpr (Depth > 1) {
      const auto a = (dot[0] + dot[2]) + (dot[1] + dot[3]);
      if constexpr (Depth > 2) total = fmaf(a, b, total);
      return a * product;
    }
    return 0;
  }

  __device__ void drain(const Inputs& args, const carry::MaskBox& box, unsigned term,
                        unsigned source, unsigned writer, bool live) const {
    const auto target = [&](unsigned j) {
      const auto digit = (start >> (8 * j)) & 255;
      return Target::of(args, box.axis(j), term, digit, source, writer, live);
    };
    target(kLeading).vector(leading);
    if constexpr (Depth == 3) target(0).add(0, total);
    if constexpr (Depth == 4) {
      target(0).add(0, total * other[1]);
      target(1).add(0, total * other[0]);
    }
  }
};

}  // namespace fsla::carry::pullback
