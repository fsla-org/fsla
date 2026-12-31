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

    //: Two successive nibbles select the bytes for two 16-leaf steps.
    __host__ __device__ unsigned select(unsigned shift) const {
      const unsigned index = selectors >> shift;
#ifdef __CUDA_ARCH__
      return ops::prmt(digits.x, digits.y, index);
#else
      const auto byte = [&](unsigned n) {
        const auto word = (n & 4) ? digits.y : digits.x;
        return (word >> (8 * (n & 3))) & 255;
      };
      return byte(index) | (byte(index >> 4) << 8);
#endif
    }
  };

  Outside other[Levels > 1 ? Levels - 1 : 1]{};

  //: A rank keeps the token's row through all bands of the stripe.
  unsigned leading, outside;
  bool live;

  __device__ void bind(const DigitProjection<Levels, kRows>& data, const ReadRows& rows,
                       unsigned lane) {
    const unsigned token = lane;
    live = token < rows.count;
    width = data.bytes - 16 * (Levels - 1);
    const auto raw = data.source[0].raw;
    const unsigned gap = rows.implicit ? 0 : (token & ~3u) * 16;
    leading =
        ops::taken_here(raw + 32 * kRows * (Levels - 1) + width * token + (width < 32 ? gap : 0));
    if constexpr (Levels > 1) outside = raw + 16 * token + gap;
  }

  //: @region read_registers
  __device__ void capture_leading() {
    vectors[0] = ops::snapshot_shared_if(leading, live);
    if (width > 16) vectors[1] = ops::snapshot_shared_if(leading + 16, live);
    if (width > 32) {
      vectors[2] = ops::snapshot_shared_if(leading + 32, live);
      vectors[3] = ops::snapshot_shared_if(leading + 48, live);
    }
  }

  __device__ void capture_outside(uint4 entry) {
    const unsigned selectors[3] = {entry.y, entry.z, entry.w};
    static_for<Levels - 1>([&](auto i) {
      const auto addr = outside + 32 * kRows * i + ((entry.x >> (8 * i)) & 8);
      other[i].digits = ops::load_shared_u64_if(addr, live);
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

  struct Products {
    float low, high;
  };

  __host__ __device__ Products products(unsigned shift, float unit, unsigned k, bool second,
                                        DigitPrefix<Levels>& prefix) const {
    if constexpr (Levels == 1) {
      return {unit, unit};
    } else {
      constexpr int parents = Levels - 2;
      const auto bytes = other[parents].select(shift);
      const auto parent = [&](unsigned offset, unsigned index) {
        return prefix.template parent<parents>(
            offset, unit, [&](auto i) { return static_cast<float>(other[i].select(index) & 255); });
      };
      const float first = parent(k, shift);
      const float low = first * static_cast<float>(bytes & 255);
      if (!second) return {low, low};
      float next = first;
      if constexpr (parents > 0) {
        if (prefix.mask[parents - 1] == 15) next = parent(k + 16, shift + 4);
      }
      return {low, next * static_cast<float>((bytes >> 8) & 255)};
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
