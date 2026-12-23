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
#include "produce/blackwell/storage.cuh"

namespace fsla::produce::blackwell {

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
  //: FIXED by a routing tile's 64 tokens of 16-byte lines, sixteen digits a block.
  static constexpr int kTileTokens = 64, kBlockDigits = 16, kLineBytes = 16;
};

//: A row with the gain columns its scales take, or a run of value octets: its passes of twelve octets and their copies.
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
  //: The hidden width's stages, a copy's stages, a pass's copies, the steps through the map, and the ring.
  int stages, stride, copies, step[2], ring, stage_bytes, slot_bytes;
};

//: A unit's reductions' reach across lanes, and a head's tiles (a CTA an SM).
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

template <int Residues, int Decode, int Stamp>
cudaError_t launch_arm(const typename ArgumentsOf<Decode>::Type& args, unsigned blocks,
                       cudaStream_t stream);

//: Named barriers: a slot's sums ready for the solvers, and released; the entry, the copies' barriers made.
struct DecodeEdge {
  __host__ __device__ static constexpr int ready(int slot) { return 1 + 2 * slot; }

  __host__ __device__ static constexpr int released(int slot) { return 2 + 2 * slot; }

  static constexpr int kEntry = 1 + 2 * DecodeForm::kSlots;
};

//: A copy of the ring: landed for the projectors, and released by them.
struct DecodeControlBlock {
  Exchange stage[DecodeForm::kMaxRing];
};

struct DecodeControls;
struct DecodeOperands;

template <class Bt>
struct DecodeStorage {
  using Tiles = SmemLayout<Bt, 1, One<DecodeControls, DecodeControlBlock>,
                           Rest<DecodeOperands, std::uint8_t>>;

  //: FIXED by the 128-byte swizzle's period, eight lines, which a copy's place and its bytes are whole in.
  static constexpr int kPeriod = 8 * Layout::kLineBytes;
  using F = DecodeForm;
  static constexpr int kRoom = static_cast<int>(Tiles::template kCount<DecodeOperands>) - kPeriod;
  static_assert(Tiles::kOwnBytes + Tiles::kBytes == Tiles::kBudget);

  static constexpr int kMaxBiasBytes =
      Layout::rounded((F::kPassOctets * F::kOctet + F::kBiasGroup) * sizeof(float),
                      Layout::kLineBytes)
      + Layout::rounded(
          (Layout::rounded(Layout::kMaxGains, F::kOctet) + F::kBiasGroup) * sizeof(float),
          Layout::kLineBytes);
  static_assert(kRoom >= F::kSlots * F::kMaxOctets * F::kBlockBytes
                             + F::kMinRing
                                   * (F::kStrideTurn * F::kStageLines * Layout::kLineBytes
                                      + kMaxBiasBytes));

  //: The measured order for whole stages is in docs/guides/blackwell/producer.md.
  static constexpr void divide(DecodeArguments& args, int octets, bool wide) {
    const int pass = octets < F::kPassOctets ? octets : F::kPassOctets;
    const int stage = (F::kStateLines + pass * F::kOctet) * Layout::kLineBytes;
    args.slot_bytes = octets * F::kBlockBytes;
    //: Each tensor copy starts on a 128-byte boundary, including the unswizzled FP32 boxes.
    args.gain_offset = Layout::rounded(args.route_bytes, Layout::kLineBytes);
    args.bias_bytes = args.gain_offset + Layout::rounded(args.gain_bytes, Layout::kLineBytes);
    const int room = kRoom - F::kSlots * args.slot_bytes;
    constexpr int kLong = F::kStrideTurn + F::kStridePhase;
    //: Three copies cover the reuse wait on the widest pass at four stages per copy.
    constexpr int kWideDepth = 3;
    const bool longer =
        args.stages > F::kStrideTurn && F::kMinRing * (kLong * stage + args.bias_bytes) <= room;
    args.stride = wide ? (longer ? kLong : F::kStrideTurn) : 1;
    args.stage_bytes = args.stride * stage;
    const int fit = room / (args.stage_bytes + args.bias_bytes);
    const int limit = wide ? kWideDepth : F::kMaxRing;
    args.ring = fit < limit ? fit : limit;
  }

  // RUN-TIME TILE DecodeOperands: TENANTS the copy ring at the low end, its bias boxes and two slots of a unit's sums at the high end;
  // DECIDED BY the hidden width and the widest unit including gains; NOT COMPILE TIME BECAUSE the hidden width, the widths, the read terms and the gains are the call's.
  __device__ static ops::SmemAddr base() {
    auto* data = Tiles::template get<DecodeOperands>();
    const auto skip = (0u - ops::smem_addr(data)) & (kPeriod - 1);
    return ops::smem_addr(data + skip);
  }

  __device__ static ops::SmemAddr slot(const DecodeArguments& args, int at) {
    return base() + static_cast<unsigned>(kRoom - (F::kSlots - at) * args.slot_bytes);
  }

  __device__ static ops::SmemAddr bias(const DecodeArguments& args, int at) {
    return base() + static_cast<unsigned>(args.ring * args.stage_bytes + at * args.bias_bytes);
  }

  __device__ static ops::SmemAddr stage(const DecodeArguments& args, int at) {
    return base() + static_cast<unsigned>(at * args.stage_bytes);
  }
};

}  // namespace fsla::produce::blackwell
