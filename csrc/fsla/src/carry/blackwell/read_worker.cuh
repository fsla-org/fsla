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

    __host__ __device__ float value(unsigned tuple) const {
      const unsigned index = selectors >> (4 * tuple);
#ifdef __CUDA_ARCH__
      return static_cast<float>(ops::prmt(digits.x, digits.y, index) & 255);
#else
      const auto word = (index & 7) < 4 ? digits.x : digits.y;
      return static_cast<float>((word >> (8 * (index & 3))) & 255);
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
  __device__ void capture(uint4 entry) {
    static_for<4>([&](auto j) {
      constexpr unsigned off = j * 16;
      if (width > off) vectors[j] = ops::snapshot_shared_if(leading + off, live);
    });
    const unsigned selectors[3] = {entry.y, entry.z, entry.w};
    static_for<Levels - 1>([&](auto i) {
      const auto addr = outside + 32 * kRows * i + ((entry.x >> (8 * i)) & 8);
      other[i].digits = ops::load_shared_u64_if(addr, live);
      other[i].selectors = selectors[i];
    });
  }

  __host__ __device__ float product(unsigned tuple, float unit, unsigned offset,
                                    DigitPrefix<Levels>& prefix) const {
    return prefix.product(offset, unit, [&](auto i) { return other[i].value(tuple); });
  }

  __device__ unsigned factor(unsigned tuple, float unit, unsigned offset,
                             DigitPrefix<Levels>& prefix) const {
    const auto f = product(tuple, unit, offset, prefix);
    return ops::pack_bf16x2(f, f);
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
    unsigned out[2];
    static_for<2>([&](auto t) { out[t] = ops::lane_broadcast(token, 16 * t + lane / 2); });
#pragma unroll 1
    for (unsigned part = 0; part < Parts; ++part) {
      const auto first = 32 * (Parts * slice + part);
      const auto values = ops::read_tensor_words({partial + 32 * part});
      const bool denominator = !slice && !part;
      ops::TensorOctet mass{};
      if (denominator) mass = ops::read_tensor_octet({partial + 32 * Parts});
      ops::tensor_reads_done();
      ops::before_tensor_handoff();
      if constexpr (Parts > 1) {
        if (gate && part + 1 == Parts) StripeTurn::release(gate, lane);
      }
      if (denominator)
        ops::red_global_add_f32_if(args.denominator + token, mass.values[0] * scale,
                                   lane < rows.count);
      uint4 pending[2][4];
      static_for<4>([&](auto j) {
        static_for<2>([&](auto h) {
          const auto field = [&](unsigned n) {
            return __float_as_uint(__uint_as_float(values.values[j * 8 + h * 4 + n]) * scale);
          };
          ops::store_shared_u128_if(scratch + 16 * vector(lane, h),
                                    {field(0), field(1), field(2), field(3)}, true);
        });
        ops::warp_sync();

        static_for<2>([&](auto t) {
          pending[t][j] = ops::load_shared_v4(scratch + 16 * vector(16 * t + lane / 2, lane % 2));
        });
        ops::warp_sync();
      });
      static_for<2>([&](auto t) {
        if (16 * t + lane / 2 < rows.count) {
          const auto ptr = args.numerator + std::uint64_t(out[t]) * width + first + 4 * (lane % 2);
          static_for<4>([&](auto j) {
            const auto& v = pending[t][j];
            if (first + 8 * j < width)
              ops::red_global_add_v4_f32(ptr + 8 * j, __uint_as_float(v.x), __uint_as_float(v.y),
                                         __uint_as_float(v.z), __uint_as_float(v.w));
          });
        }
      });
    }
  }
};
}  // namespace fsla::carry::blackwell
