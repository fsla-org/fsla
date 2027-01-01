// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Capture one token per lane and retain its unchanged leading digits.
#pragma once

#include "common/carry/expansion.cuh"

namespace fsla::carry {

struct ReadRows {
  unsigned count, first, id;
  bool implicit;

  __host__ __device__ static constexpr ReadRows of(unsigned ref, unsigned rows, unsigned quarter,
                                                   unsigned lane, unsigned pair) {
    constexpr unsigned span = plan::CarryBlock::kQuarter;
    const unsigned offset = quarter * span;
    const unsigned left = rows > offset ? rows - offset : 0;
    const unsigned start = (ref - InstructionBatch::kPackets) * InstructionBatch::kPacket + offset;
    const bool identity = ref >= InstructionBatch::kPackets;
    return {left < span ? left : span, start,
            identity ? start + lane : (pair >> (16 * (lane & 1))) & 65535, identity};
  }
};

template <int Levels>
struct ReadBand {
  static constexpr unsigned kRows = plan::CarryBlock::kQuarter;
  uint4 vectors[4]{};
  unsigned width;

  struct Outside {
    uint2 digits;
    unsigned selectors;

    //: Consecutive nibbles select bytes in increasing leaf order.
    __host__ __device__ unsigned select(unsigned shift) const {
      const unsigned index = selectors >> shift;
#ifdef __CUDA_ARCH__
      return ops::prmt(digits.x, digits.y, index);
#else
      const auto byte = [&](unsigned n) {
        const auto word = (n & 4) ? digits.y : digits.x;
        return (word >> (8 * (n & 3))) & 255;
      };
      return byte(index) | (byte(index >> 4) << 8) | (byte(index >> 8) << 16)
             | (byte(index >> 12) << 24);
#endif
    }
  };

  Outside other[Levels > 1 ? Levels - 1 : 1]{};

  //: A rank keeps the token's row through all bands of the stripe.
  unsigned leading, outside;
  bool live;

  //: @region read_registers
  __device__ void capture_leading() {
    vectors[0] = ops::snapshot_shared_if(leading, live);
    if (width > 16) vectors[1] = ops::snapshot_shared_if(leading + 16, live);
    if (width > 32) {
      vectors[2] = ops::snapshot_shared_if(leading + 32, live);
      vectors[3] = ops::snapshot_shared_if(leading + 48, live);
    }
  }

  //: One aligned row covers every band using this landing. Keep
  //: both octets until a changed origin calls for another transfer.
  uint4 aligned[Levels > 1 ? Levels - 1 : 1]{};

  __device__ void capture_outside() {
    static_for<Levels - 1>(
        [&](auto i) { aligned[i] = ops::snapshot_shared_if(outside + 32 * kRows * i, live); });
  }

  __host__ __device__ void select_band(uint4 entry) {
    const unsigned selectors[3] = {entry.y, entry.z, entry.w};
    static_for<Levels - 1>([&](auto i) {
      const auto v = aligned[i];
      const bool high = (entry.x >> (8 * i)) & 8;
      other[i].digits = high ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y);
      other[i].selectors = selectors[i];
    });
  }

  //: The first outside stride is the full leading width, even across
  //: register bands. Only a stride of 16 can split two 16-leaf steps.
  __host__ __device__ static unsigned lead_mask(const DigitProjection<Levels, kRows>& data) {
    if constexpr (Levels == 1)
      return ~0u;
    else
      return (1u << data.source[Levels - 2].shift) - 1;
  }

  template <class T>
  struct Factors {
    T a, b, c, d;
  };

  //: A permutation supplies up to four final outside digits. The
  //: tuple stride is the leading width. Short bands stop at their last K=16.
  template <class Pack>
  __host__ __device__ auto factors(unsigned shift, float unit, unsigned k, unsigned width,
                                   unsigned batch, unsigned tuples, DigitPrefix<Levels>& prefix,
                                   Pack pack) const -> Factors<decltype(pack(unit))> {
    if constexpr (Levels == 1) {
      const auto f = pack(unit);
      return {f, f, f, f};
    } else {
      constexpr unsigned parents = Levels - 2;
      const unsigned bytes = other[parents].select(shift);
      auto parent = [&](unsigned pos, unsigned offset) {
        return prefix.template parent<parents>(
            pos, unit, [&](auto i) { return float(other[i].select(offset) & 255); });
      };
      const float a = parent(k, shift);
      const auto product = [&](float ancestor, unsigned index) {
        const auto digit = [&] {
#ifdef __CUDA_ARCH__
          // An immediate selector places a middle byte in a zero word.
          if (index == 8 || index == 16) return ops::prmt(0u, bytes, 4 + (index >> 3));
#endif
          return (bytes >> index) & 255u;
        }();
        const float f = ancestor * float(digit);
        return pack(f);
      };

      const auto f0 = product(a, 0);
      //: Aligned power-of-two batches cover one, two or four tuples.
      //: A parent may change only if its stride is smaller than the batch.
      //: Preserve prefix order when it changes. Otherwise fan out once.
      const bool four = tuples == 4;
      if constexpr (parents > 0) {
        if (prefix.mask[parents - 1] < batch - 1) {
#ifdef __CUDA_ARCH__
          k = ops::taken_here(k);
#endif
          const auto f1 = product(parent(k + width, shift + 4), 8);
          if (four) {
            const auto f2 = product(parent(k + 32, shift + 8), 16);
            const auto f3 = product(parent(k + 48, shift + 12), 24);
            return {f0, f1, f2, f3};
          }
          if (width == 32) return {f0, f0, f1, f1};
          return {f0, f1, f0, f1};
        }
      }
      if (four) return {f0, product(a, 8), product(a, 16), product(a, 24)};
      if (tuples == 1) return {f0, f0, f0, f0};
      const auto f1 = product(a, 8);
      if (width == 32) return {f0, f0, f1, f1};
      return {f0, f1, f0, f1};
    }
  }

  struct LeadingVector {
    ByteOctet low, high;

    __device__ static LeadingVector of(uint4 v) {
      return {ByteOctet::raw({v.x, v.y}), ByteOctet::raw({v.z, v.w})};
    }

    __device__ ops::TensorWords8 scale(unsigned factor) const {
      const auto lo = low.scale(factor), hi = high.scale(factor);
      return {{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w}};
    }
  };
};

}  // namespace fsla::carry
