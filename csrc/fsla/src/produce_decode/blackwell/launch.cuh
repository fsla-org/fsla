// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include "common/produce/routing.cuh"

namespace fsla::produce_decode::blackwell {

using produce::Divisor;
using produce::kSoftmax;
using produce::kEntmax15;
using produce::kSparsemax;
using Layout = plan::ProduceGeometry;

struct Planes {
  std::uint8_t* digits[2];
  float* scale[2];
};

struct DecodeForm {
  //: FIXED by the family spec's roles and registers (docs/specs/kernels/producer/blackwell.md#the-decode-form).
  static constexpr int kProjectors = 3, kSupply = 3, kFirstSolver = 4, kSequences = 16, kLanes = 32;
  static constexpr int kWarps = kFirstSolver + kSequences, kThreads = kWarps * kLanes;
  static constexpr int kHandoffThreads = (kWarps - 1) * kLanes;
  static constexpr int kEntryRegisters = 96, kProjectorRegisters = 160, kSolverRegisters = 72;
  static constexpr int kStampedSolverRegisters =
      (kWarps * kEntryRegisters - kFirstSolver * kProjectorRegisters) / kSequences;
  //: FIXED by the register tensor step (8 columns by 16 of hidden) and a stage's four steps, a chain each.
  static constexpr int kOctet = 8, kStepK = 16, kSteps = Layout::kStageK / kStepK;
  static constexpr int kWarpOctets = 4, kPassOctets = kProjectors * kWarpOctets;
  //: FIXED by an octet's sums and 16 bytes that turn a block's banks by four words (no conflict in eight lanes).
  static constexpr int kSumBytes = kSequences * kOctet * static_cast<int>(sizeof(float));
  static constexpr int kBlockBytes = kSumBytes + 16;
  //: FIXED by a row's planes, its own and one a read term tied to it, and by the widest row with the head's gains.
  static constexpr int kMaxOutputs = 1 + Layout::kMaxTerms;
  static constexpr int kMaxOctets =
      Layout::kTileColumns / kOctet + (kMaxOutputs + kOctet - 1) / kOctet;
  static constexpr int kMaxPasses = (kMaxOctets + kPassOctets - 1) / kPassOctets;
  //: FIXED by a pass's weight runs, its logits' and its gains', a box of 8 << k columns a set bit of a run's octets.
  static constexpr int kBoxes = 4, kMaxCopies = 6;
  static constexpr int kValueOctets = 2, kValueColumns = kValueOctets * kOctet;
  static constexpr int kMaxUnits = Layout::kMaxRows + Layout::kTileColumns / kValueColumns;
  //: FIXED by a stage's rows: the group's sixteen sequences' hidden states, then a pass's weight columns.
  static constexpr int kStateLines = kSequences, kStageLines = kStateLines + kPassOctets * kOctet;
  //: FIXED by the controls tile's barriers, the copies in flight where a copy is many stages, and two slots of sums.
  static constexpr int kMaxRing = 8, kMinRing = 2, kSlots = 2;
  //: FIXED by a 16-byte load's phase of eight lanes, two rows: a row's lines past the row before it, modulo eight.
  static constexpr int kStridePhase = 8, kStrideTurn = 4;

  //: The tensor copy starts at a 16-byte quantum. One extra quantum covers a partial first one.
  static constexpr int kBiasGroup = sizeof(uint4) / sizeof(float);

  static constexpr std::uint8_t kValues = 3;
};

struct DecodeUnit {
  std::uint16_t source, width;
  std::uint8_t octets, logits, reach, kind, level, outputs, passes;
  bool gained;
  std::uint8_t side[DecodeForm::kMaxOutputs];
  std::int8_t gain[DecodeForm::kMaxOutputs];
  std::uint8_t copies[DecodeForm::kMaxPasses];
  std::uint32_t copy[DecodeForm::kMaxPasses][DecodeForm::kMaxCopies];
};

struct DecodeMaps {
  CUtensorMap states, route_bias, gain_bias;
  CUtensorMap weights[2 * DecodeForm::kBoxes];
};

struct DecodeArguments {
  DecodeMaps maps;
  DecodeUnit unit[DecodeForm::kMaxUnits];
  //: Each tile's first unit, and the units after the last.
  std::uint8_t first[DecodeForm::kMaxUnits + 1];
  Planes level[Layout::kMaxLevels];
  //: A bias map's first float of head zero, and its box size in bytes.
  int route_start, gain_start, route_bytes, gain_bytes, gain_offset, bias_bytes;
  const float* route_bias;
  __nv_bfloat16* values;
  Divisor per_tiles, per_heads;
  std::uint16_t aligned[Layout::kMaxLevels];
  int batch, heads, channels, terms, routing_columns, gain_columns;
  int stages, stride, copies, step[2], ring, stage_bytes, slot_bytes;
};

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

template <int Stamp>
cudaError_t launch_arm(const DecodeArguments& args, unsigned blocks, cudaStream_t stream);

}  // namespace fsla::produce_decode::blackwell
