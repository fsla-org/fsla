// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// What a decode launch of the producer hands its CTAs, and the launch's cut of a head into decode tiles
// (docs/specs/kernels/producer/blackwell.md#the-decode-form).
#pragma once

#include <cuda_bf16.h>

#include <cstdint>

#include "common/atoms/address.cuh"
#include "common/smem_layout.cuh"
#include "produce/blackwell/launch.cuh"

namespace fsla::produce::blackwell {

struct DecodeForm {
  //: FIXED by the roles of the family spec, four projector warps and a solver warp a sequence, of 32 lanes each.
  static constexpr int kProjectors = 4, kSequences = 16, kLanes = 32;
  static constexpr int kWarps = kProjectors + kSequences, kThreads = kWarps * kLanes;
  //: FIXED by the registers the CTA moves between its warpgroups (the family spec's decode registers).
  static constexpr int kEntryRegisters = 96, kProjectorRegisters = 160, kSolverRegisters = 72;
  //: FIXED by the register tensor step (8 columns, 16 of hidden; a 16-byte load feeds two) and four chains a pass.
  static constexpr int kOctet = 8, kStepK = 16, kChunk = 32, kCells = 4;
  //: FIXED by the tensor pipe: sixteen chains a row keep it full, and a hidden width is cut in eight at most.
  static constexpr int kFillCells = kProjectors * kCells, kMaxSlices = 8;
  //: FIXED by a cell's sums and 16 bytes that turn a block's banks by four words (no conflict in eight lanes).
  static constexpr int kSumBytes = kSequences * kOctet * static_cast<int>(sizeof(float));
  static constexpr int kBlockBytes = kSumBytes + 16;
  //: FIXED by a row's planes, its own and one a read term tied to it, and by the widest row with their gain columns.
  static constexpr int kMaxOutputs = 1 + Layout::kMaxTerms;
  static constexpr int kMaxOctets =
      Layout::kTileColumns / kOctet + (kMaxOutputs + kOctet - 1) / kOctet;
  //: FIXED by two octets of values a unit, and by a unit a row or a run of value octets.
  static constexpr int kValueOctets = 2, kValueColumns = kValueOctets * kOctet;
  static constexpr int kMaxUnits = Layout::kMaxRows + Layout::kTileColumns / kValueColumns;
  //: FIXED by the sixteen named barriers, two a slot beside the CTA's own, and by the solve codes, a unit of values none.
  static constexpr int kMinRing = 2, kMaxRing = 7;
  static constexpr std::uint8_t kValues = 3;
  //: FIXED by a routing tile's 64 tokens of 16-byte lines, sixteen digits a block.
  static constexpr int kTileTokens = 64, kBlockDigits = 16, kLineBytes = 16;
};

//: A row with the gain columns its scales take, or a run of a head's value octets (docs/guides/blackwell/producer.md).
struct DecodeUnit {
  std::uint16_t source, width;
  std::uint8_t octets, logits, slices, reach, kind, level, outputs;
  bool gained;
  std::uint8_t side[DecodeForm::kMaxOutputs];
  std::int8_t gain[DecodeForm::kMaxOutputs];
  Divisor wrap;
  int span;

  __host__ __device__ constexpr int cells() const { return octets * slices; }
};

struct DecodeArguments {
  DecodeUnit unit[DecodeForm::kMaxUnits];
  std::uint8_t
      first[DecodeForm::kMaxUnits + 1];  //: each tile's first unit, and the units after the last
  Planes level[Layout::kMaxLevels];
  const __nv_bfloat16* hidden_states;
  const __nv_bfloat16* route_weights;
  const __nv_bfloat16* value_weights;
  const float* route_bias;
  const float* gain_bias;
  __nv_bfloat16* values;
  Divisor per_tiles, per_heads;
  std::uint16_t aligned[Layout::kMaxLevels];
  int batch, heads, hidden, channels, terms, routing_columns, gain_columns;
  int ring, slot_bytes;
};

//: A unit's slices (chains to fill the tensor pipe), its reductions' reach, and a head's tiles (a CTA an SM).
__host__ __device__ constexpr int decode_slices(int octets) {
  int slices = 1;
  while (octets * slices < DecodeForm::kFillCells && slices < DecodeForm::kMaxSlices) slices *= 2;
  return slices;
}

__host__ __device__ constexpr int decode_reach(int lanes) {
  int width = 1;
  while (width < lanes) width *= 2;
  return width / 2;
}

__host__ __device__ constexpr std::int64_t decode_tiles(std::int64_t sms, std::int64_t heads,
                                                        std::int64_t units) {
  const std::int64_t fit = sms / heads;
  return fit < 1 ? 1 : fit < units ? fit : units;
}

template <int Decode>
struct ArgumentsOf {
  using Type = Arguments;
};

template <>
struct ArgumentsOf<1> {
  using Type = DecodeArguments;
};

template <int Residues, int Decode>
cudaError_t launch_arm(const typename ArgumentsOf<Decode>::Type& args, unsigned blocks,
                       cudaStream_t stream);

//: A slot's two hand-offs, named barriers of the whole CTA: its sums ready for the solvers, and released by them.
struct DecodeEdge {
  __host__ __device__ static constexpr int ready(int slot) { return 1 + 2 * slot; }

  __host__ __device__ static constexpr int released(int slot) { return 2 + 2 * slot; }
};

struct DecodeSums;

template <class Bt>
struct DecodeStorage {
  using Tiles = SmemLayout<Bt, 1, Rest<DecodeSums, std::uint8_t>>;

  static constexpr int kSumsBytes = static_cast<int>(Tiles::template kCount<DecodeSums>);
  static_assert(Tiles::kOwnBytes + Tiles::kBytes == Tiles::kBudget);
  static_assert(kSumsBytes
                >= DecodeForm::kMinRing * DecodeForm::kMaxOctets * DecodeForm::kBlockBytes);

  // RUN-TIME TILE DecodeSums: TENANTS each ring slot's blocks of a row's partial sums, a block a slice and octet;
  // DECIDED BY the call's widest unit and its slices; NOT COMPILE TIME BECAUSE the widths, the read terms and the gains are the call's.
  __device__ static ops::SmemAddr slot(const DecodeArguments& args, int at) {
    return ops::smem_addr(Tiles::template get<DecodeSums>() + at * args.slot_bytes);
  }
};

}  // namespace fsla::produce::blackwell
