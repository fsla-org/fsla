// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The decode form's shared memory and hand-offs (docs/specs/kernels/producer/blackwell.md#the-decode-form).
#pragma once

#include <cstdint>

#include "common/atoms/address.cuh"
#include "common/smem_layout.cuh"
#include "produce/blackwell/decode.cuh"
#include "produce/blackwell/storage.cuh"

namespace fsla::produce::blackwell {

//: A row's ring slot: its sums ready for the solvers, and released by them.
struct DecodeControlBlock {
  Exchange slot[DecodeForm::kMaxRing];
};

struct DecodeControls;
struct DecodeSums;

template <class Bt>
struct DecodeStorage {
  using Tiles =
      SmemLayout<Bt, 1, One<DecodeControls, DecodeControlBlock>, Rest<DecodeSums, std::uint8_t>>;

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
