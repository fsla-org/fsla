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

struct WriterIds;
struct ReaderIds;
struct Packets;

//: A lane copies one 16-byte line per strip. Indices are linear in token order.
template <int Share>
struct ValueLayout {
  static constexpr unsigned kLines = Share / 8;
  static constexpr unsigned kRows = ops::kBallotLanes / kLines;
  static constexpr unsigned kCopies = plan::CarryLayout::kUnit / kRows;
  static_assert(kCopies == 2 || kCopies == 4);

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
  static constexpr int kFold = kSlabs * kN;
  static constexpr int kColumns = kFold + kSteps * 8;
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

  using Tiles = SmemLayout<
      Bt, 1, One<Controls, ControlBlock>,
      Fixed<Headers, plan::CarrySlot, Layout::kStreams * Layout::kHeaders>,
      Fixed<WriterIds, unsigned, Layout::kStreams * Layout::kHeaders * Layout::kMaxUnits * kUnit>,
      Fixed<ReaderIds, unsigned, kReaders * 2 * kUnit>,
      Fixed<Packets, uint4, kLayout.packet_bytes() / kLineBytes>,
      Fixed<Publication, std::uint16_t, kLayout.leaves()>,
      Reserved<Image, uint4, kLayout.image_bytes() / kLineBytes>, Rest<Payload, std::uint8_t>>;

  static constexpr int kCapacity = Tiles::kBudget;
  static_assert(Tiles::kOwnBytes + Tiles::kBytes == kCapacity);
  static_assert(Tiles::kAlign == Layout::kTileAlignment);
  static_assert(kValueBytes % kLayout.swizzle_bytes() == 0);
  static_assert(Tiles::template kCount<Payload> - kLayout.payload_slack()
                == kCapacity - kLayout.fixed_bytes() + kValueBytes);
  static_assert(kCapacity >= kLayout.minimum_bytes());

  __host__ __device__ static constexpr unsigned permute(unsigned row) {
    return (row & ~15u) | ((row & 2) << 2) | ((row & 12) >> 1) | (row & 1);
  }

  __host__ __device__ static constexpr unsigned image_line(unsigned row, unsigned skew) {
    return row / kUnit * (2 * kN + 8) + skew;
  }

  __host__ __device__ static constexpr int image(int row, int octet, int skew) {
    return image_line(row, skew) + ((row >> 3) & 1) * (kN + 1) + 8 * octet
           + ((row + 3 * ((row >> 3) & 1)) & 7);
  }

  //: Consecutive K16 image runs start 2N+8 lines apart before skew.
  //: On a 32-leaf boundary the second run sets bit four without carrying.
  __host__ __device__ static constexpr unsigned image_step(unsigned shift, unsigned mask) {
    return 2 * kN + 8 + ((16u >> shift) & mask);
  }

  //: Within a writer window, each complete group of 64 tokens spans all
  //: digit blocks. The final group contributes just its selected block and row.
  __host__ __device__ static constexpr unsigned writer_line(unsigned entry, unsigned pitch,
                                                            unsigned block) {
    return entry + (entry & ~63u) * (pitch / 1024 - 1) + block * 64;
  }

  __host__ __device__ static constexpr int ones(const plan::CarryRings& rings) {
    return (rings.writer_units[0] + rings.writer_units[1]) * kValueBytes;
  }

  __device__ static ops::SmemAddr ids(unsigned stream, unsigned unit) {
    return ops::smem_addr(Tiles::template get<WriterIds>())
           + (stream * Layout::kHeaders * Layout::kMaxUnits + unit) * kUnit * 4;
  }

  //: The descriptor's swizzle base offset is zero. Both streams and the ones block
  //: follow the same aligned origin in whole value strips.
  __host__ __device__ static constexpr unsigned payload_skip(unsigned base) {
    constexpr unsigned alignment = kLayout.swizzle_bytes();
    return (0u - base) & (alignment - 1);
  }

  // RUN-TIME TILE Payload: TENANTS gathered values and mass column;
  // DECIDED BY writer count and strip capacity; NOT COMPILE TIME BECAUSE density chooses the tiles.
  __device__ static ops::SmemAddr payload(int offset) {
    auto* data = Tiles::template get<Payload>();
    const auto skip = payload_skip(ops::smem_addr(data));
    return ops::smem_addr(data + skip + offset);
  }
};

}  // namespace fsla::carry::blackwell
