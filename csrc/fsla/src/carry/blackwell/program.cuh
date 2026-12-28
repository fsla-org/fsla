// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One producer per page, with one lifetime for control and packets.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/static_for.cuh"
#include "plan/carry_layout.h"

namespace fsla::carry::blackwell {

//: A delivery contains up to one instruction per lane and up to one 16-token packet per lane.
//: Control x = window, y = shape, z/w = the instruction's own source fields.
struct InstructionBatch {
  static constexpr unsigned kActions = plan::CarryBlock::kQuarter, kPackets = kActions;
  static constexpr unsigned kPacket = plan::CarryBlock::kPacket, kPad = UINT16_MAX;
  uint4 header;
  uint4 instruction[kActions];
};

struct TokenPayload {
  uint4 lines[2 * InstructionBatch::kPackets];

  //: Each group of eight producer lanes writes distinct bank quartets.
  __host__ __device__ static constexpr unsigned line(unsigned packet, unsigned half) {
    const unsigned mix = ((packet >> 2) ^ (packet >> 4)) & 3;
    return 32 * half + (packet ^ mix ^ (4 * half));
  }

  __host__ __device__ static constexpr unsigned word(unsigned packet, unsigned pair) {
    return 4 * line(packet, pair >> 2) + (pair & 3);
  }
};

struct BatchHeader {
  unsigned count, packets;

  __host__ __device__ constexpr bool live(unsigned lane) const { return (packets >> lane) & 1; }
};

//: FIXED by 32 records plus one header and 32 packets of 16 halfwords.
static_assert(sizeof(InstructionBatch) == 528 && sizeof(TokenPayload) == 1024);

//: One stripe belongs to one tile. The owning warp can batch packets from unrelated stripes.
struct ReadStripe {
  //: FIXED by the read accumulator height.
  static constexpr unsigned kRows = 128;
  static constexpr unsigned kPackets = kRows / InstructionBatch::kPacket;
  unsigned first, rows, packets;

  __host__ __device__ static constexpr unsigned count(unsigned length) {
    return (length + kRows - 1) / kRows;
  }

  __host__ __device__ static constexpr ReadStripe at(unsigned length, unsigned local) {
    const unsigned left = length - kRows * local;
    const unsigned rows = left < kRows ? left : kRows;
    const unsigned packets = (rows + InstructionBatch::kPacket - 1) / InstructionBatch::kPacket;
    return {local * kPackets, rows, length == 4 * plan::CarryLayout::kPage ? 0u : packets};
  }

  __host__ __device__ constexpr uint4 encode(unsigned window, unsigned list, unsigned tile_bits,
                                             unsigned slot) const {
    const unsigned tile = list & ((1u << tile_bits) - 1);
    const unsigned ref = packets ? slot * kPackets : InstructionBatch::kPackets + first;
    return {window, (1u << 31) | ((rows - 1) << 16) | ref, tile, list >> tile_bits};
  }
};

//: Assign whole lists before loading masks. With fewer lists than streams only
//: the stripe range is split. Every participant derives its range locally.
struct ReadAssignment {
  unsigned first, step, width, part, parts;

  __host__ __device__ static constexpr ReadAssignment of(unsigned tiles, unsigned terms,
                                                         unsigned stream) {
    constexpr auto streams = plan::CarryBlock::kSchedulers;
    const unsigned lists = tiles * terms;
    if (lists < streams) {
      //: For three lists the last two producers split the last list.
      const unsigned list = ((stream + 1) * lists - 1) / streams;
      const unsigned parts = lists == 3 ? 1 + unsigned(list == 2) : streams >> (lists >> 1);
      const unsigned begin = lists == 3 ? list : list * parts;
      return {list, lists, 1, stream - begin, parts};
    }
    const unsigned width = tiles >= 16 ? 4 : tiles >= 8 ? 2 : 1;
    return {stream * width, streams * width, width, 0, 1};
  }

  __host__ __device__ constexpr unsigned start(unsigned stripes) const {
    return (stripes * part) >> (parts >> 1);
  }

  __host__ __device__ constexpr unsigned end(unsigned stripes) const {
    return (stripes * (part + 1)) >> (parts >> 1);
  }
};

}  // namespace fsla::carry::blackwell
