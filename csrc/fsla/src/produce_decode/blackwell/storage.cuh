// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The copy ring, sum slots and their publication edges.
#pragma once

#include "common/atoms/address.cuh"
#include "common/resource/credit.cuh"
#include "common/resource/stage.cuh"
#include "common/smem_layout.cuh"
#include "produce_decode/blackwell/launch.cuh"

namespace fsla::produce_decode::blackwell {

//: Named barriers: a slot's sums ready for the solvers, and released; the entry, the copies' barriers made.
struct DecodeEdge {
  __host__ __device__ static constexpr int ready(int slot) { return 1 + 2 * slot; }

  __host__ __device__ static constexpr int released(int slot) { return 2 + 2 * slot; }

  static constexpr int kEntry = 1 + 2 * DecodeForm::kSlots;
};

//: A copy of the ring: landed for the projectors, and released by them.
struct DecodeControlBlock {
  resource::Credit stage[DecodeForm::kMaxRing];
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

}  // namespace fsla::produce_decode::blackwell
