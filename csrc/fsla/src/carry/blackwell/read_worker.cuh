// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A rank retains its tensor rows through transfer, expansion and drain.
#pragma once

#include "carry/blackwell/image.cuh"
#include "common/atoms/reduce.cuh"

namespace fsla::carry::blackwell {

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

    //: Two successive nibbles select the bytes for a pair of K16 steps.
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
  //: register bands. Only a stride of 16 can split a pair of K16 steps.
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

struct ReadDrain {
  //: Each vector of four channels is stored and loaded once.
  __host__ __device__ static constexpr unsigned vector(unsigned row, unsigned half) {
    return 2 * row + (half ^ ((row >> 2) & 1));
  }

  //: Drain one 32-channel part at a time. The preceding part retires
  //: before the next capture can reuse its registers and transpose scratch.
  //: @region read_reduction
  template <unsigned Parts>
  __device__ static void run(const ScheduleInputs& args, unsigned partial, ops::SmemAddr scratch,
                             unsigned slice, unsigned lane, ReadRows rows, unsigned row,
                             float scale, ops::SmemAddr gate) {
    const unsigned width = args.writers.channels;
    const auto token = row + (lane < rows.count ? rows.id : 0);
    const auto index = ops::taken_here(lane);
    const unsigned first = 32 * Parts * slice;
    float* out[2];
    static_for<2>([&](auto t) {
      const auto target = ops::lane_broadcast(token, 16 * t + lane / 2);
      out[t] =
          ops::pin_address(args.numerator + std::uint64_t(target) * width + first + 4 * (lane % 2));
    });
    static_for<Parts>([&](auto part) {
      const auto values = ops::read_tensor_words({partial + 32 * part});
      const bool denominator = !slice && !part;
      ops::TensorOctet mass{};
      if (denominator) mass = ops::read_tensor_octet({partial + 32 * Parts});
      ops::tensor_reads_done();
      ops::before_tensor_handoff();
      if constexpr (Parts > 1) {
        if (gate && part + 1 == Parts) StripeTurn::release(gate, lane);
      }
      const unsigned start = first + 32 * part;
      if (start >= width) return;
      if (denominator)
        ops::red_global_add_f32_if(args.denominator + token, mass.values[0] * scale,
                                   lane < rows.count);
      uint4 pending[2][4];
      static_for<4>([&](auto j) {
        static_for<2>([&](auto h) {
          const auto field = [&](unsigned n) {
            return __float_as_uint(__uint_as_float(values.values[j * 8 + h * 4 + n]) * scale);
          };
          ops::store_shared_u128_if(scratch + 16 * vector(index, h),
                                    {field(0), field(1), field(2), field(3)}, true);
        });
        ops::warp_sync();

        static_for<2>([&](auto t) {
          pending[t][j] = ops::load_shared_v4(scratch + 16 * vector(16 * t + index / 2, index % 2));
        });
        ops::warp_sync();
      });
      const auto groups = min(32u, width - start) / 8;
      ops::red_global_add_rows<32 * decltype(part)::value>(
          out, pending, groups, lane / 2 < rows.count, 16 + lane / 2 < rows.count);
    });
  }
};
}  // namespace fsla::carry::blackwell
