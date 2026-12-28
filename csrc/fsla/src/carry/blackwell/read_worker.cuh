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

//: A K32 batch can cross a tuple boundary or occupy one half of
//: a wider leading vector. A K16 tail consumes the first operand only.
struct ReadPair {
  unsigned offset, width;

  __host__ __device__ constexpr bool upper() const { return (offset & (width - 1)) != 0; }

  __host__ __device__ constexpr bool advance(unsigned band) const {
    return offset + 32 < band && !((offset + 32) & (width - 1));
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
    live = lane < rows.count;
    width = data.bytes - 16 * (Levels - 1);
    const auto raw = data.source[0].raw;
    const unsigned gap = rows.implicit ? 0 : (lane & ~3u) * 16;
    leading =
        ops::taken_here(raw + 32 * kRows * (Levels - 1) + width * lane + (width < 32 ? gap : 0));
    if constexpr (Levels > 1) outside = ops::taken_here(raw + 16 * lane + gap);
  }

  //: @region read_registers
  __device__ void capture(uint4 entry) {
    vectors[0] = ops::snapshot_shared_if(leading, live);
    if (width > 16) vectors[1] = ops::snapshot_shared_if(leading + 16, live);
    if (width > 32) {
      vectors[2] = ops::snapshot_shared_if(leading + 32, live);
      vectors[3] = ops::snapshot_shared_if(leading + 48, live);
    }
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

  //: Capture both channel groups before the first transpose. The
  //: warp owns every row it drains, including across scratch reuse.
  template <unsigned Parts>
  __device__ static void run(const ScheduleInputs& args, unsigned partial, ops::SmemAddr scratch,
                             unsigned slice, unsigned lane, ReadRows rows, unsigned row,
                             float scale) {
    ops::TensorWords32 chunks[Parts];
    const unsigned width = ops::warp_uniform(args.writers.channels);
    const unsigned first = 32 * Parts * slice;
    static_for<Parts>([&](auto i) { chunks[i] = ops::read_tensor_words({partial + 32 * i}); });
    ops::TensorOctet mass{};
    if (!slice) mass = ops::read_tensor_octet({partial + 32 * Parts});
    const auto token = row + (lane < rows.count ? rows.id : 0);
    float* out[2];
    float factor[2];
    static_for<2>([&](auto t) {
      const auto dest = ops::lane_broadcast(token, 16 * t + lane / 2);
      out[t] = ops::pin_address(args.numerator + std::uint64_t(dest) * width + 4 * (lane % 2));
      factor[t] = ops::lane_broadcast(scale, 16 * t + lane / 2);
    });
    ops::tensor_reads_done();
    ops::before_tensor_handoff();
    if (!slice)
      ops::red_global_add_f32_if(args.denominator + token, mass.values[0] * scale,
                                 lane < rows.count);
    static_for<Parts>([&](auto i) {
      const unsigned part = first + 32 * i;
      if (part >= width) return;
      const auto& values = chunks[i];
      uint4 pending[2][4];
      static_for<4>([&](auto j) {
        static_for<2>([&](auto h) {
          const auto field = [&](unsigned n) { return values.values[j * 8 + h * 4 + n]; };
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
          const auto ptr = out[t] + part;
          static_for<4>([&](auto j) {
            const auto& v = pending[t][j];
            if (j == 0 || part + 8 * j < width)
              ops::red_global_add_v4_f32(
                  ptr + 8 * j, __uint_as_float(v.x) * factor[t], __uint_as_float(v.y) * factor[t],
                  __uint_as_float(v.z) * factor[t], __uint_as_float(v.w) * factor[t]);
          });
        }
      });
    });
  }
};
}  // namespace fsla::carry::blackwell
