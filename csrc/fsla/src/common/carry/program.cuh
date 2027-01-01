// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One producer per page, with one lifetime for control and packets.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/static_for.cuh"
#include "plan/carry_layout.h"

namespace fsla::carry {

//: The instruction and its prepared coordinates occupy separate uint4 planes.
//: Each rank returns its credit after its last use of the record and token IDs.
struct Instruction {
  uint4 work, operands;
};

//: Phase positions are fold 2w and read 2w+1. A dedicated producer
//: visits only the positions assigned to its physical worker.
struct PhaseStream {
  unsigned first, step, local;

  __host__ __device__ static constexpr PhaseStream of(unsigned team, unsigned workers,
                                                      unsigned fresh) {
    const bool shared = workers == plan::CarryBlock::kSchedulers;
    const bool reader = team >= workers;
    return {reader ? 2 * fresh + 1 : 0, shared ? 1u : 2u, reader ? team - workers : team};
  }

  __host__ __device__ constexpr unsigned next(unsigned position, unsigned fresh) const {
    return position + step + unsigned(step == 1 && position == 0 && fresh);
  }
};

//: Read the entry image before reusing its bytes in the same window.
struct WindowPhases {
  unsigned team, folders, fresh;

  __host__ __device__ constexpr bool reads(unsigned window) const { return window >= fresh; }

  __host__ __device__ constexpr bool folds() const { return team < folders; }
};

struct InstructionBatch {
  static constexpr unsigned kActions = plan::CarryBlock::kQuarter, kPackets = kActions;
  static constexpr unsigned kPacket = plan::CarryBlock::kPacket;
  static constexpr unsigned kRuns = plan::CarryBlock::kRuns;
  uint4 header;
  uint4 work[kRuns], operands[kRuns];

  __host__ __device__ static constexpr unsigned index(unsigned run, unsigned field) {
    return 16 * (field / 4) + 4 * run + field % 4;
  }
};

static_assert(sizeof(Instruction) == 2 * sizeof(uint4));
static_assert(sizeof(InstructionBatch)
              == sizeof(uint4) + InstructionBatch::kRuns * sizeof(Instruction));

struct TokenPayload {
  uint4 lines[2 * InstructionBatch::kPackets];

  //: Adjacent packets stay together. Each four-packet group flips the
  //: two vector halves so eight publishing lanes hit eight bank quartets.
  __host__ __device__ static constexpr unsigned line(unsigned packet, unsigned half) {
    return 2 * packet + (half ^ ((packet >> 2) & 1));
  }

  __host__ __device__ static constexpr unsigned word(unsigned packet, unsigned pair) {
    return 4 * line(packet, pair >> 2) + (pair & 3);
  }
};

static_assert(sizeof(TokenPayload) == plan::CarryBlock::kPayloadBytes);

struct ReadRun {
  unsigned ref, last, tile, repeats;

  __host__ __device__ constexpr unsigned encode() const {
    return ref | ((last - 1) << 9) | (tile << 16) | ((repeats - 1) << 22);
  }

  __host__ __device__ static constexpr ReadRun decode(unsigned fields) {
    return {fields & 511, 1 + ((fields >> 9) & 127), (fields >> 16) & 63,
            1 + ((fields >> 22) & 63)};
  }
};

//: FIXED by the read scheduling policy. One default run spans at most
//: the 512 tokens representable by a full explicit page.
inline constexpr unsigned kReadRepeats = 4;

template <unsigned Rows, unsigned Repeats = kReadRepeats>
struct ReadStripe {
  static_assert(Repeats > 0);
  static constexpr unsigned kRepeats = Repeats;
  static constexpr unsigned kPackets = Rows / InstructionBatch::kPacket;
  static constexpr unsigned kPayload = InstructionBatch::kPackets / kPackets;
  static constexpr unsigned kCapacity = Repeats < kPayload ? Repeats : kPayload;

  __host__ __device__ static constexpr unsigned count(unsigned length) {
    return (length + Rows - 1) / Rows;
  }

  //: Identity references are absolute packet offsets in the window.
  __host__ __device__ static constexpr ReadRun identity(unsigned tile, unsigned start,
                                                        unsigned end) {
    const unsigned left = end - start;
    return {InstructionBatch::kPackets + start * kPackets, Rows, tile,
            left < kRepeats ? left : kRepeats};
  }

  //: Intersect a list's ordinal stripe interval with one packet page.
  __host__ __device__ static constexpr ReadRun clip(unsigned tile, unsigned length, unsigned begin,
                                                    unsigned end, unsigned page) {
    const unsigned start = begin > page ? begin : page;
    const unsigned stop = end < page + kCapacity ? end : page + kCapacity;

    const unsigned tail = stop == end ? 1 + (length - 1) % Rows : Rows;
    return {(start - page) * kPackets, tail, tile, stop > start ? stop - start : 0u};
  }
};

//: Assign whole lists before loading masks. With fewer lists than streams only
//: the stripe range is split. Every participant derives its range locally.
struct ReadAssignment {
  unsigned first, step, width, part, parts;

  __host__ __device__ static constexpr ReadAssignment of(unsigned tiles, unsigned terms,
                                                         unsigned stream, unsigned streams) {
    const unsigned lists = tiles * terms;
    if (lists < streams) {
      //: For three lists the last two producers split the last list.
      //: Both supported counts have log2(streams) equal to streams / 2.
      const unsigned list = ((stream + 1) * lists - 1) >> (streams >> 1);
      const unsigned parts = lists == 3 ? 1 + unsigned(list == 2) : streams >> (lists >> 1);
      const unsigned begin = lists == 3 ? list : list * parts;
      return {list, lists, 1, stream - begin, parts};
    }
    const unsigned width = tiles >= 4 && !(lists & (4 * streams - 1))   ? 4
                           : tiles >= 2 && !(lists & (2 * streams - 1)) ? 2
                                                                        : 1;
    return {stream * width, streams * width, width, 0, 1};
  }

  __host__ __device__ constexpr unsigned start(unsigned stripes) const {
    return (stripes * part) >> (parts >> 1);
  }

  __host__ __device__ constexpr unsigned end(unsigned stripes) const {
    return (stripes * (part + 1)) >> (parts >> 1);
  }
};

}  // namespace fsla::carry
