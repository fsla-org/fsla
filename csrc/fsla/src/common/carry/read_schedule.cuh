// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Read stripe coordinates, landing reuse and page publication.
#pragma once

#include "common/carry/mask_supply.cuh"
#include "common/carry/projection.cuh"
#include "common/carry/pages.cuh"

namespace fsla::carry {

//: Read capture consumes bits 3..7 of each origin. The selectors carry
//: the low three bits, leaving room for the landing lifetime.
struct ReadLanding {
  //: FIXED by the unused low bit of the eight-byte origin encoding.
  static constexpr unsigned kResident = 1;
  //: FIXED by the five high bits of each byte in the packed origin word.
  static constexpr unsigned kOrigin = 0xf8f8f8f8u;

  //: Aligned tile origins leave every varying digit bit disjoint.
  //: The lowest high-nibble bit above the band offset sets the period.
  template <int Levels>
  __host__ __device__ static unsigned period(const MaskBox& box, unsigned read,
                                             unsigned band_bits) {
    unsigned varying = 0;
    static_for<Levels>([&](auto i) {
      const auto bits = (box.extent_shift >> (8 * i)) & 255;
      const auto shift = (box.digit_shift >> (8 * i)) & 255;
      varying |= (((1u << bits) - 1) & ~15u) << shift;
    });
    const unsigned changes = (varying | read) >> band_bits;
    return changes ? changes & -changes : 1u;
  }

  __host__ __device__ static constexpr unsigned encode(unsigned x, unsigned previous, bool first) {
    const bool same = ((x ^ previous) & 0xf0f0f0f0u) == 0;
    return (x & kOrigin) | ((!first && same) ? kResident : 0);
  }

  __host__ __device__ static constexpr bool starts(unsigned x) { return !(x & kResident); }
};

//: The leading vector is last. All other selectors are in product
//: order. A rank can consume the constant prefix without permuting bytes.
template <int Levels>
__host__ __device__ uint4 read_entry(const MaskBox& box, unsigned list, unsigned offset,
                                     unsigned band) {
  using Projection = DigitProjection<Levels, 16>;
  const auto x = Projection::origin(box, offset, list);
  const auto prev = offset ? Projection::origin(box, offset - band, list) : 0;
  const unsigned head = ReadLanding::encode(x, prev, !offset);
  const auto widths = box.ordered(box.extent_shift);
  const auto shifts = box.ordered(box.digit_shift);
  const auto lead = widths >> (8 * (Levels - 1));
  unsigned spec[3]{};
  static_for<Levels - 1>([&](auto i) {
    const unsigned shift = (shifts >> (8 * i)) & 255;
    const unsigned mask = (1u << ((widths >> (8 * i)) & 255)) - 1;
    const unsigned start = (x >> (8 * i)) & 255;
    static_for<8>([&](auto j) {
      const unsigned k = j << lead;
      if (k < band) spec[i] |= ((start + ((k >> shift) & mask)) & 7) << (4 * j);
    });
  });
  return {head, spec[0], spec[1], spec[2]};
}

template <unsigned Rows, bool Gradient = false>
struct ReadProgram {
  using Stripe = ReadStripe<Rows>;
  ReadAssignment owner;
  unsigned first, tile_bits, origin, output, band_shift;
  const uint4* bands;

  __host__ __device__ constexpr unsigned begin(unsigned count) const {
    return owner.start(Stripe::count(count)) * Rows;
  }

  __host__ __device__ constexpr unsigned end(unsigned count) const {
    const auto limit = owner.end(Stripe::count(count)) * Rows;
    return limit < count ? limit : count;
  }

  //: A bundle never crosses a term boundary. The upper nibble survives
  //: replacing a full-window run with its next consecutive stripe.
  __host__ __device__ constexpr unsigned encode(ReadRun run) const {
    if constexpr (Gradient) return run.encode() | ((first >> tile_bits) << 28);
    return run.encode();
  }

  __device__ Instruction record(ReadRun run, bool live) const {
    const unsigned x =
        ops::load_shared_u32_if(ops::smem_addr(bands) + 16 * (run.tile << band_shift), live);
    return {{encode(run), origin, output, Gradient ? x : x & ReadLanding::kOrigin},
            {x & 240u, (x >> 8) & 240u, (x >> 16) & 240u, (x >> 24) & 240u}};
  }

  __device__ void identity(PageWriter& writer, const IdStage& ids, unsigned list) const {
    constexpr unsigned stripes = plan::CarryBlock::kWindow / Rows;
    const auto begin = owner.start(stripes);
    const auto end = owner.end(stripes);
    const auto tile = (first + list) & ((1u << tile_bits) - 1);
    auto ins = record(Stripe::identity(tile, begin, end), writer.lane == 0);
#pragma unroll 1
    for (unsigned at = begin; at < end; at += Stripe::kRepeats) {
      ins.work.x = encode(Stripe::identity(tile, at, end));
      writer.deliver<!Gradient>(ids, ins, 1, 0, false, writer.lane);
    }
  }

  __device__ void emit(PageWriter& writer, const IdStage& ids, uint4 counts, unsigned start,
                       unsigned width, unsigned capacity) const {
    const unsigned lane = writer.lane;
    const auto source = min(3u, lane);
    const auto n = member(counts, source);
    const auto cutoff = min(end(n), start + capacity);
    const unsigned size =
        source < width && n != plan::CarryBlock::kWindow && cutoff > start ? cutoff - start : 0;
    const auto count = Stripe::count(size);
    const unsigned limit = ops::lane_prefix_incl<4>(count);
    const unsigned total = ops::warp_uniform(ops::lane_broadcast(limit, 3));
    const auto e0 = ops::lane_broadcast(limit, 0);
    const auto e1 = ops::lane_broadcast(limit, 1);
    const auto e2 = ops::lane_broadcast(limit, 2);
#pragma unroll 1
    for (unsigned at = 0; at < total; at += Stripe::kCapacity) {
      const auto run =
          Stripe::clip((first + source) & ((1u << tile_bits) - 1), size, limit - count, limit, at);
      const bool present = lane < width && run.repeats != 0;
      const auto mask = ops::lane_ballot(present);
      const unsigned slot =
          present ? ops::bit_count(mask & ((1u << lane) - 1)) : InstructionBatch::kRuns;
      const auto ordinal = min(at + lane / Stripe::kPackets, total - 1);
      const auto list = (ordinal >= e0) + (ordinal >= e1) + (ordinal >= e2);
      const auto local = ordinal - ops::lane_broadcast(limit - count, list);
      const auto packet = lane % Stripe::kPackets;
      const auto offset = local * Rows + 16 * packet;
      const auto length = ops::lane_broadcast(size, list);
      const auto ins = record(run, present);
      writer.deliver<!Gradient>(ids, ins, ops::bit_count(mask), IdStage::base(list, width) + offset,
                                lane / Stripe::kPackets < Stripe::kCapacity
                                    && at + lane / Stripe::kPackets < total && offset < length,
                                slot);
    }
  }
};

}  // namespace fsla::carry
