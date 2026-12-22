// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Ordered routing axes and private fold packets (docs/guides/blackwell/carry.md).
#pragma once

#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/handoff.cuh"
#include "carry/blackwell/storage.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/mma.cuh"
#include "common/atoms/tensor.cuh"

namespace fsla::carry::blackwell {

struct Axis {
  //: FIXED by the routing layout of 64 tokens per 16-digit block.
  static constexpr unsigned kBlockBytes = 64 * plan::CarryLayout::kUnit;

  const std::uint8_t* data;
  unsigned pitch, level, shift, mask;

  __host__ __device__ constexpr unsigned coordinate(unsigned row) const {
    return (row >> shift) & mask;
  }

  __host__ __device__ static constexpr unsigned within(unsigned token, unsigned field) {
    return (field >> 4) * kBlockBytes + (token & 63) * 16;
  }

  __host__ __device__ constexpr std::uint64_t offset(unsigned token, unsigned field,
                                                     unsigned first_tile) const {
    return std::uint64_t{first_tile + (token >> 6)} * pitch + within(token, field);
  }

  __device__ const std::uint8_t* line(unsigned token, unsigned field,
                                      unsigned first_tile = 0) const {
    return data + offset(token, field, first_tile);
  }
};

template <int Depth>
struct Fragment {
  Axis axis[Depth];
  unsigned span;

  __device__ static Fragment open(const Arguments& args, const Routes& routes,
                                  const plan::CarryTraversal& side, Box<Depth> box, Digits order,
                                  unsigned terms) {
    Fragment result{};
    result.span = 1;
    const unsigned tile = box.head * (unsigned(args.tokens) >> 6) * terms;
    static_for<Depth>([&](auto i) {
      const auto j = side.order[i];
      result.span *= side.extent[i];
      static_for<Depth>([&](auto k) {
        if (j == k) {
          const auto pitch = args.tile_bytes[k];
          result.axis[i] = {routes.digits[k] + std::uint64_t{tile} * pitch, pitch,
                            static_cast<unsigned>(j), digit(order, k), digit(box.mask, k)};
        }
      });
    });
    return result;
  }
};

__device__ inline float byte_value(unsigned byte) {
  return __fsub_rn(__uint_as_float(0x4b000000u | byte), 8388608.0f);
}

template <class Bt, int Depth, int Share>
struct Expand {
  using S = Storage<Bt, Depth, Share>;
  using T = Tensor<Share>;
  Fragment<Depth> map;
  unsigned rank, lane;
  ops::TensorAddress start;
  ops::SmemAddr scratch;
  const float* writer;
  unsigned field[Depth];

  __device__ static Expand open(const Arguments& args, Box<Depth> box, unsigned rank,
                                unsigned member, unsigned lane, unsigned base) {
    Expand result{
        Fragment<Depth>::open(args, args.write, args.record->fold, box, box.fold, 1),
        rank,
        lane,
        {base + (rank << 21) + T::kFold},
        ops::smem_addr(S::Tiles::template get<Packets>()) + (2 * rank + member) * 2 * kBytes,
        args.write_factor + box.head * args.tokens,
        {}};
    static_for<Depth>([&](auto i) {
      const auto axis = result.map.axis[i];
      result.field[i] =
          digit(box.origin, axis.level) | axis.coordinate(lane * 64 + rank * S::kUnit);
    });
    return result;
  }

  //: The ring and both partial blocks start at zero: a row no step writes reads as zero.
  __device__ void initialize() const {
    static_for<kSteps>([&](auto i) { ops::write_tensor_octet(start + T::operand(i), {}); });
    static_for<T::kN / 8>(
        [&](auto i) { ops::write_tensor_octet(start + (T::kPartial - T::kFold) + 8 * i, {}); });
    ops::tensor_writes_done();
    ops::before_tensor_handoff();
    ops::warp_sync();
  }

  static constexpr unsigned kBytes = ops::kBallotLanes * (16 + Depth * 4);
  static_assert(kBytes * 2 * kWorkers == S::kLayout.packet_bytes());

  struct Packet {
    unsigned row, count;
    unsigned select[Depth];
  };

  //: @region routing
  __device__ Packet fetch(unsigned bank, unsigned row, unsigned count, unsigned token) const {
    Packet packet{row, count, {}};
    const auto dst = scratch + bank * kBytes;
    if (ops::lane_any(count != 0)) {
      const bool live = lane < count;
      static_for<Depth>([&](auto i) {
        const auto digit = ops::lane_broadcast(field[i], row >> 6);
        const auto* line = map.axis[i].line(token, digit);
        if constexpr (i == 0) {
          ops::stage_run_if<16>(dst + lane * 16, line, live);
        } else {
          const auto at = dst + 512 + (i - 1) * 128 + lane * 4;
          packet.select[i] = at + (digit & 3);
          ops::stage_run_if<4>(at, line + (digit & 12), live);
        }
      });
      ops::stage_run_if<4>(dst + kBytes - 128 + lane * 4, writer + token, live);
    }
    return packet;
  }

  __device__ uint4 weights(uint2 words, unsigned packed, unsigned first) const {
    const unsigned k = first + 4 * (lane % 4);
    const auto x = ops::lane_broadcast(packed, k);
    const auto y = ops::lane_broadcast(packed, k + 2);
    const auto a = ops::byte_pairs(words.x);
    const auto b = ops::byte_pairs(words.y);
    const auto mul = [](unsigned v, unsigned f) {
      return ops::mul_bf16x2(ops::mul_bf16x2(v, 0x7f007f00u), f);
    };
    return {mul(a.x, x), mul(a.y, y), mul(b.x, x), mul(b.y, y)};
  }

  //: @region coefficients
  __device__ void fill(unsigned bank, const Packet& packet, unsigned step) const {
    const auto src = scratch + bank * kBytes;
    const auto line = src + (lane % 16) * 16;
    const auto low = ops::load_byte_matrix_transposed(line);
    const auto high = ops::load_byte_matrix_transposed(line + 256);
    float f = ops::load_shared_f32(src + kBytes - 128 + lane * 4);
    static_for<Depth - 1>(
        [&](auto i) { f *= byte_value(ops::load_shared_u8(packet.select[i + 1])); });
    const auto rounded = ops::pack_bf16x2(f, ops::lane_xor(f, 1));
    const auto packed = ops::mul_bf16x2(rounded, 0x42804280u);
    const auto address = start + ((packet.row & 64) << 14) + T::operand(step);
    ops::write_tensor_stripe(address, weights(low, packed, 0));
    if (ops::lane_all(packet.count > 16))
      ops::write_tensor_stripe(address + T::operand(1), weights(high, packed, 16));
    ops::tensor_writes_done();
    ops::before_tensor_handoff();
  }
};

}  // namespace fsla::carry::blackwell
