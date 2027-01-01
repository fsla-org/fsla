// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Fold packet, lane ownership and the tensor and shared operand layouts.
#pragma once

#include "common/carry/fold.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/tensor.cuh"
#include "common/static_for.cuh"

namespace fsla::carry {

struct FoldTiles {
  //: FIXED by four state banks, eight metadata columns and the tensor allocation.
  static constexpr unsigned kColumns = 512, kState = 256, kInput = 264;
  //: FIXED by four BF16 steps at eight operand columns per step.
  static constexpr unsigned kReadColumns = 32;
  static constexpr unsigned kPartial = kInput + plan::CarryBlock::kReadTeams * kReadColumns;

  __host__ __device__ static constexpr unsigned read_input(unsigned team) {
    return kInput + team * kReadColumns;
  }

  __host__ __device__ static constexpr unsigned read_steps(unsigned band) {
    return band < 2 * kReadColumns ? band / 16 : kReadColumns / 8;
  }

  __host__ __device__ static constexpr unsigned mass_column(unsigned team) {
    return kColumns - 8 * (team + 1);
  }

  //: One input port per physical worker. Fold uses it as two stages.
  __host__ __device__ static constexpr unsigned input(unsigned team) { return kInput + 16 * team; }

  __host__ __device__ static constexpr unsigned partial_column(unsigned team, unsigned share) {
    return kPartial + (share + plan::CarryLayout::kDen) * team;
  }

  static constexpr unsigned kSelectors =
      plan::CarryBlock::kFixedBytes - plan::CarryBlock::kControlBytes;

  __host__ __device__ static constexpr unsigned octets(unsigned width, unsigned split) {
    return (width < split ? width : split) / 8;
  }

  //: Rotate whole 16-byte vectors, preserving the order of both octets.
  __host__ __device__ static constexpr unsigned rotation(unsigned k, unsigned octets) {
    const unsigned pair = k ^ (k >> 1);
    return 16 * (pair & ((octets - 1) >> 1));
  }

  __host__ __device__ static constexpr unsigned line(unsigned leaf, unsigned k, unsigned rank) {
    const unsigned side = (rank & 1) ^ ((k >> 2) & 1);
    return 32 * (leaf / 8) + 4 * (k / 2) + 2 * side + (k & 1);
  }

  template <bool Signed = false>
  __device__ static void clear(unsigned base, unsigned team, unsigned rank) {
    const unsigned row = base + (rank << 21);
    ops::TensorWords8 zero{};
    static_for<8>([&](auto i) { ops::write_tensor_words({row + 64 * team + 8 * i}, zero); });
    if constexpr (!Signed) ops::write_tensor_words({row + mass_column(team)}, zero);
    if (!team) {
      ops::TensorWords8 metadata;
      static_for<8>([&](auto i) { metadata.values[i] = rank & 1 ? 0x44ee44eeu : 0xee44ee44u; });
      ops::write_tensor_words({row + kState}, metadata);
    }
    ops::tensor_writes_done();
    ops::before_tensor_handoff();
  }
};

struct FoldPacket {
  unsigned pair, first, count;

  //: The largest ID is 4095, so advancing the low half cannot carry into the high half.
  __host__ __device__ static constexpr unsigned consecutive(unsigned packet, unsigned lane) {
    const unsigned even = packet * InstructionBatch::kPacket + 2 * (lane >> 2);
    return even * ((1u << 16) + 1) + (1u << 16);
  }

  __host__ __device__ static constexpr unsigned advance(unsigned initial, unsigned repeat) {
    constexpr unsigned step = InstructionBatch::kPacket;
    return initial + (step | (step << 16)) * repeat;
  }

  __host__ __device__ static constexpr unsigned position(unsigned k) {
    return 2 * (k & 7) + (k >> 3);
  }

  __host__ __device__ static constexpr unsigned owner(unsigned k) { return 4 * (k & 7) + (k >> 3); }
};

//: A two-rank bank can divide explicit tokens instead of its leaf interval.
//: The two channel fragments still consume both IDs from every adjacent pair.
struct FoldPartition {
  unsigned paired, side;

  __host__ __device__ static constexpr FoldPartition of(unsigned banks, unsigned part,
                                                        bool identity) {
    const unsigned pair = banks == 2 && !identity;
    return {pair, pair ? part : 0};
  }

  __host__ __device__ constexpr unsigned rows(unsigned count) const {
    return (count + paired - side) >> paired;
  }

  //: Spread coefficient rows across banks without changing value or
  //: scale ownership. A group of eight lanes still covers every low K.
  __host__ __device__ static constexpr unsigned expand_lane(unsigned lane, unsigned width,
                                                            unsigned split) {
    const auto size = width < split ? width : split;
    const auto mix = size == 16 || size == 32 ? (lane & 4u) << 1 : 0;
    return lane ^ ((lane & 6u) << 2) ^ mix;
  }

  __host__ __device__ constexpr unsigned k(unsigned lane) const {
    return paired ? 8 * side + (lane & 7) : lane & 15;
  }

  __host__ __device__ constexpr unsigned row(unsigned lane) const {
    return paired ? lane & 7 : FoldPacket::position(k(lane));
  }

  __host__ __device__ constexpr unsigned leaf(unsigned lane, unsigned span, unsigned split) const {
    return (paired && (lane & 8) ? span : 0) + (span >= 16 && lane >= 16 ? split : 0);
  }

  __host__ __device__ constexpr bool supplies(unsigned lane) const {
    return (lane & 3) < 2 && (!paired || (lane & 1) == side);
  }
};

}  // namespace fsla::carry
