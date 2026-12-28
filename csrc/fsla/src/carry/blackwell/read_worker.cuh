// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A rank keeps a stripe's same 32 rows through transfer, K steps and drain.
#pragma once

#include "carry/blackwell/image.cuh"
#include "common/atoms/reduce.cuh"

namespace fsla::carry::blackwell {

struct ReadRows {
  unsigned count, first, id;
  bool implicit;

  __host__ __device__ static constexpr ReadRows of(unsigned ref, unsigned rows, unsigned quarter,
                                                   unsigned lane, unsigned pair) {
    const unsigned offset = quarter * Layout::kQuarter;
    const unsigned left = rows > offset ? rows - offset : 0;
    const unsigned start = (ref - InstructionBatch::kPackets) * InstructionBatch::kPacket + offset;
    const bool identity = ref >= InstructionBatch::kPackets;
    return {left < 32 ? left : 32, start,
            identity ? start + lane : (pair >> (16 * (lane & 1))) & 65535, identity};
  }
};

template <int Levels>
struct ReadBand {
  //: At most 28 packed words. A 128-byte leading run alone would need 32.
  uint4 vectors[4]{};

  struct Outside {
    uint2 digits;
    unsigned spec;

    __host__ __device__ float value(unsigned k) const {
      const unsigned shift = spec & 15, mask = (spec >> 4) & 7;
      const unsigned index = (spec >> 8) + ((k >> shift) & mask);
#ifdef __CUDA_ARCH__
      return static_cast<float>(ops::prmt(digits.x, digits.y, index) & 255);
#else
      const auto word = index < 4 ? digits.x : digits.y;
      return static_cast<float>((word >> (8 * (index & 3))) & 255);
#endif
    }
  };

  Outside other[Levels > 1 ? Levels - 1 : 1]{};
  unsigned width;

  //: @region read_registers
  __device__ void capture(const DigitProjection<Levels, 32>& data, const ReadRows& rows,
                          unsigned lane, unsigned offset) {
    const bool live = lane < rows.count;
    unsigned addr[Levels], spec[Levels], vector = 0;
    width = 0;
    static_for<Levels>([&](auto i) {
      const auto& src = data.source[i];
      const unsigned at = src.raw + src.panel.bytes * lane
                          + (rows.implicit || src.panel.bytes >= 32 ? 0 : (lane & ~3u) * 16);
      if (i == data.leading) {
        vector = at;
        width = src.mask + 1;
      }
      const unsigned x = src.panel.displacement + (data.advance(i, offset) & 15);
      addr[i] = at + (x & 8);
      spec[i] = src.shift | (src.mask << 4) | ((x & 7) << 8);
    });
    static_for<4>([&](auto j) {
      vectors[j] = ops::snapshot_shared_if(vector + 16 * j, live & (width > 16 * j));
    });
    static_for<Levels - 1>([&](auto i) {
      const bool move = i >= data.leading;
      other[i].digits = ops::load_shared_u64_if(move ? addr[i + 1] : addr[i], live);
      other[i].spec = move ? spec[i + 1] : spec[i];
    });
  }

  //: @region read_expansion
  __device__ unsigned factor(unsigned k, float unit) const {
    static_for<Levels - 1>([&](auto i) { unit *= other[i].value(k); });
    return ops::pack_bf16x2(unit, unit);
  }

  struct LeadingVector {
    ByteOctet low, high;

    __device__ static LeadingVector of(uint4 v) {
      return {ByteOctet::raw({v.x, v.y}), ByteOctet::raw({v.z, v.w})};
    }

    __device__ ops::TensorWords8 scale(unsigned f) const {
      const auto lo = low.scale(f), hi = high.scale(f);
      return {{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w}};
    }
  };

  //: A pair stays within its band. Across two outside tuples the leading
  //: vector repeats, while the FP32 factor follows the new tuple.
  __device__ ops::TensorWords8 second(unsigned inner, unsigned outer, unsigned f, float unit,
                                      LeadingVector first) const {
    if (width == 16) return first.scale(factor(outer + 16, unit));
    return LeadingVector::of(inner ? vectors[3] : vectors[1]).scale(f);
  }
};

struct ReadDrain {
  //: Each vector of four channels is stored and loaded once.
  __host__ __device__ static constexpr unsigned vector(unsigned row, unsigned half) {
    return 2 * row + (half ^ ((row >> 2) & 1));
  }

  //: @region read_reduction
  __device__ static void run(const ScheduleInputs& args, unsigned partial, ops::SmemAddr scratch,
                             unsigned slice, unsigned lane, ReadRows rows, unsigned row,
                             float scale) {
    const auto values = ops::read_tensor_words({partial});
    ops::TensorOctet mass{};
    if (!slice) mass = ops::read_tensor_octet({partial + 32});
    const unsigned width = args.writers.channels;
    const auto token = row + (lane < rows.count ? rows.id : 0);
    unsigned out[2];
    static_for<2>([&](auto t) { out[t] = ops::lane_broadcast(token, 16 * t + lane / 2); });
    ops::tensor_reads_done();
    ops::before_tensor_handoff();
    if (!slice)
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
        const auto ptr =
            args.numerator + std::uint64_t(out[t]) * width + 32 * slice + 4 * (lane % 2);
        static_for<4>([&](auto j) {
          const auto& v = pending[t][j];
          if (32 * slice + 8 * j < width)
            ops::red_global_add_v4_f32(ptr + 8 * j, __uint_as_float(v.x), __uint_as_float(v.y),
                                       __uint_as_float(v.z), __uint_as_float(v.w));
        });
      }
    });
  }
};
}  // namespace fsla::carry::blackwell
