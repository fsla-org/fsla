// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Per-warp bulk copy destinations (docs/guides/blackwell/readout.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/smem_layout.cuh"
#include "readout/blackwell/walk.cuh"

namespace fsla::readout::blackwell {

struct Slots;
struct Barriers;

struct alignas(uint4) Slot {
  float num[kNumFloats];
  float den[kMaxRows];

  //: In each group of eight lanes, four take the high half first to cover all 32 banks.
  __host__ __device__ static constexpr bool high_first(unsigned lane) { return (lane & 4u) != 0; }
};

template <class Bt>
struct Storage {
  static constexpr unsigned kDepth =
      Bt::kTraits.caps.smem_per_cta_optin / (kWarps * (sizeof(Slot) + sizeof(std::uint64_t)));
  static constexpr int kSlots = kWarps * kDepth;
  using Tiles =
      SmemLayout<Bt, 1, Reserved<Slots, Slot, kSlots>, Reserved<Barriers, std::uint64_t, kSlots>>;
  static_assert(kDepth >= 2);
  static_assert(Tiles::kBytes <= Tiles::kBudget);
};

}  // namespace fsla::readout::blackwell
