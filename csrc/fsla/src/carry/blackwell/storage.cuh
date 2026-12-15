// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Carry storage, in 16-byte shared lines and 32-bit tensor columns (docs/guides/blackwell/carry.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "carry/blackwell/handoff.cuh"
#include "common/atoms/address.cuh"
#include "common/smem_layout.cuh"
#include "plan/carry_layout.h"

namespace fsla::carry::blackwell {

struct Image;
struct Publication;
struct Headers;
struct Controls;
struct Payload;

struct Stream {
  int tokens, routes, scales, values;
};

//: A lane copies one 16-byte line per strip. A vector of row indices serves every strip.
template <int Share>
struct ValueLayout {
  static constexpr unsigned kLines = Share / 8;
  static constexpr unsigned kRows = ops::kBallotLanes / kLines;
  static constexpr unsigned kCopies = plan::CarryLayout::kUnit / kRows;
  static_assert(kCopies == 2 || kCopies == 4);

  __host__ __device__ static constexpr unsigned index(unsigned position) {
    return (position % kRows) * kCopies + position / kRows;
  }

  __host__ __device__ static constexpr unsigned first(unsigned lane) {
    return lane / kLines * kCopies;
  }

  __host__ __device__ static constexpr unsigned column(unsigned slice, unsigned lane) {
    return slice * Share + (lane % kLines) * 8;
  }

  //: Row numbers fit below the sign bit. A padded row or missing channel clears its line.
  __host__ __device__ static constexpr unsigned limit(unsigned column, unsigned channels) {
    return column < channels ? (1u << 31) : 0u;
  }

  __host__ __device__ static constexpr unsigned line(unsigned lane, unsigned copy) {
    const auto first = lane ^ ((lane >> 3) & (kLines - 1));
    const auto strip = copy * ops::kBallotLanes;
    return (first ^ ((strip >> 3) & (kLines - 1))) + strip;
  }
};

template <int Share>
struct Tensor {
  static constexpr int kN = Share + plan::CarryLayout::kDen;
  static constexpr int kSlabs = plan::CarryLayout::kStateChannels / Share / 128;
  static constexpr int kOutput = kSlabs * kN;
  static constexpr int kFold = kOutput + kN;
  static constexpr int kRead = kFold + kSteps * 8;
  static constexpr int kColumns = kRead + kSteps * 8;
  //: FIXED by the SM100 single-CTA tensor memory allocation
  static constexpr int kCapacity = 512;
  static_assert(kColumns <= kCapacity);

  __host__ __device__ static constexpr int lane(int row) {
    return ((row & 48) << 1) | ((row & 64) >> 2) | (row & 15);
  }

  __host__ __device__ static constexpr int row(int rank, int lane) {
    return 16 * rank + (lane & 15) + 4 * (lane & 16);
  }

  __host__ __device__ static constexpr int state(int row) { return row / 128 * kN; }

  __host__ __device__ static constexpr int bank(int bank, int row) { return lane(bank * 64 + row); }

  __host__ __device__ static constexpr int operand(int step) { return (step % kSteps) * 8; }
};

template <class Bt, int Depth, int Share>
struct Storage {
  using Layout = plan::CarryLayout;
  static constexpr Layout kLayout{Depth, Share};
  static constexpr int kN = Tensor<Share>::kN;
  static constexpr int kUnit = Layout::kUnit;
  static constexpr int kValueBytes = kLayout.ones_bytes();
  static constexpr int kLineBytes = sizeof(uint4);

  using Tiles = SmemLayout<Bt, 1, One<Controls, ControlBlock>,
                           Fixed<Headers, plan::CarrySlot, Layout::kStreams * Layout::kHeaders>,
                           Fixed<Publication, std::uint16_t, kLayout.leaves()>,
                           Reserved<Image, uint4, kLayout.image_bytes() / kLineBytes>,
                           Rest<Payload, std::uint8_t>>;

  static constexpr int kCapacity = Tiles::kBudget;
  static_assert(Tiles::kOwnBytes + Tiles::kBytes == kCapacity);
  static_assert(Tiles::template kCount<Payload> == kCapacity - kLayout.fixed_bytes() + kValueBytes);
  static_assert(kCapacity >= kLayout.minimum_bytes());

  __host__ __device__ static constexpr int image(int row, int octet, int skew) {
    return row / kUnit * (2 * kN + 8) + skew + ((row >> 3) & 1) * (kN + 1) + 8 * octet + (row & 7);
  }

  __host__ __device__ static constexpr int ones(const plan::CarryRings& rings) {
    return (rings.writer_units[0] + rings.writer_units[1]) * kValueBytes;
  }

  //: All values and ones precede the planes. A routing line holds one token's 16 adjacent digits.
  __host__ __device__ static constexpr Stream stream(const plan::CarryRings& rings, int write_lines,
                                                     int read_lines, int index) {
    const int writers = rings.writer_units[0] + rings.writer_units[1];
    const int before = index == 0 ? 0 : (index == 1 ? rings.writer_units[0] : writers);
    const int routes = ones(rings) + kValueBytes;
    const int scales =
        routes + kUnit * kLineBytes * (writers * write_lines + rings.reader_units * read_lines);
    const int scale_bytes = kLayout.writer_bytes(0) - kLayout.reader_bytes(0) - kValueBytes;
    const int tokens = scales + writers * scale_bytes;
    return {tokens + before * kUnit * 4, routes + before * write_lines * kUnit * kLineBytes,
            scales + before * scale_bytes, before * kValueBytes};
  }

  // RUN-TIME TILE Payload: TENANTS values, ones, routing planes, scales and token indices;
  // DECIDED BY tile line counts and units per stream; NOT COMPILE TIME BECAUSE density chooses the tiles.
  __device__ static ops::SmemAddr payload(int offset) {
    return ops::smem_addr(Tiles::template get<Payload>()) + offset;
  }
};

}  // namespace fsla::carry::blackwell
