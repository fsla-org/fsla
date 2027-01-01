// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Intra pullback buffers and the participants on each reuse edge.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/address.cuh"
#include "common/atoms/mma.cuh"
#include "common/resource/credit.cuh"
#include "common/resource/stage.cuh"
#include "common/smem_layout.cuh"
#include "plan/intra_backward_layout.h"

namespace fsla::intra_backward::blackwell {

namespace layout = plan::intra_backward;
using layout::kPanel;
using layout::kRows;
using layout::Layout;
using Signal = std::uint64_t;

//: FIXED by the 128-row tile, four tensor lane quarters, two column halves and a support warpgroup.
inline constexpr int kWorkers = 8, kDrainWarps = 4, kIssuer = kWorkers + kDrainWarps,
                     kCopy = kIssuer + 1, kConvert = kCopy + 1, kDerivative = kConvert + 1;
inline constexpr int kWarps = kDerivative + 1;
inline constexpr int kStages = layout::kTerms + layout::kMaxDepth - 1;
inline constexpr int kLineBytes = sizeof(uint4);
inline constexpr int kGram = layout::kPool, kDot = kGram + 2 * kPanel, kPacked = kDot + kPanel;
static_assert(kPacked + kPanel == Layout::kColumns);

struct Route {
  Signal raw;
  resource::Credit converted;
};

struct Handoffs {
  Route route[kStages];
  resource::Credit vectors[layout::kMaxDepth], swap[Layout::kSwapSlots], grams[2], dot, packed[2];
  Signal owner_rows, owner_vectors, output;
  unsigned tensor;

  //: Each active issuer commits its own last read. Neither issuer can retire its peer.
  __device__ void initialize(int i, const layout::Stripe& stripe, bool grams_used) {
    const bool factors = stripe.targets != 0;
    if (i < kStages) {
      ops::mbar_init(ops::smem_addr(&route[i].raw), 1);
      route[i].converted.initialize(1, kWorkers + grams_used + factors);
    }
    if (i < layout::kMaxDepth) vectors[i].initialize(1, kWorkers + factors + stripe.value);
    if (i < Layout::kSwapSlots) swap[i].initialize(kDrainWarps, 1);
    if (i < 2) {
      grams[i].initialize(1, kWorkers);
      packed[i].initialize(kWorkers, 1);
    }
    if (!i) {
      dot.initialize(1, kWorkers);
      ops::mbar_init(ops::smem_addr(&owner_rows), kDrainWarps);
      ops::mbar_init(ops::smem_addr(&owner_vectors), 1);
      ops::mbar_init(ops::smem_addr(&output), 2);
    }
  }
};

struct Controls;
struct DrainRows;
struct Inputs;

//: RUN-TIME TILE Inputs: TENANTS raw and expanded routing stages, scales, seeds, owner and
//: streamed vectors, trailing zero lines. DECIDED BY Shape::placement and the launch grid.
//: NOT COMPILE TIME BECAUSE actual widths, term groups and live owner counts vary in one arm.
//: Copy completion and converter publication precede the final reader releases.
template <class Bt>
struct Storage {
  static constexpr int kZeros = kPanel * Layout::kBlockDigits;
  using Tiles = SmemLayout<Bt, 1, One<Controls, Handoffs>,
                           Reserved<DrainRows, float, layout::kDrain / sizeof(float)>,
                           Rest<Inputs, unsigned char>>;
  static_assert(Tiles::kOwnBytes + kZeros + layout::kLine <= layout::kControl);
  static constexpr auto kLimit = Tiles::kBudget;

  static constexpr unsigned reservation(int bytes) {
    return Tiles::template reserved_to<Inputs>(bytes - layout::kControl - layout::kDrain
                                               + layout::kLine + kZeros);
  }

  __device__ static ops::SmemAddr origin() {
    return (ops::smem_addr(Tiles::template get<Inputs>()) + layout::kLine - 1)
           & ~(layout::kLine - 1);
  }
};

struct Level {
  unsigned width, raw, wide, panels, span;
  ops::MatrixDescriptor gram{};

  //: The TMA swizzle repeats every eight 128-byte groups, truncated at the panel width.
  __host__ __device__ constexpr unsigned line(int row, int byte) const {
    const unsigned at = row * span + (byte & (Layout::kLineBytes - 1));
    const unsigned mask = (span / kLineBytes - 1) * kLineBytes;
    return raw + (byte / Layout::kLineBytes) * kPanel * Layout::kLineBytes
           + (at ^ ((at >> 3) & mask));
  }
};

__host__ constexpr Level level(const layout::Shape& shape, const layout::Stripe& stripe, int i) {
  const unsigned w = shape.widths[i];
  const unsigned span = w > Layout::kLineBytes ? Layout::kLineBytes : w;
  const auto gram =
      span == Layout::kLineBytes       ? ops::MatrixDescriptor::k_panel<Layout::kLineBytes>(0)
      : span == Layout::kLineBytes / 2 ? ops::MatrixDescriptor::k_panel<Layout::kLineBytes / 2>(0)
      : span == Layout::kLineBytes / 4 ? ops::MatrixDescriptor::k_panel<Layout::kLineBytes / 4>(0)
                                       : ops::MatrixDescriptor::k_planes(0, 0);
  return {w,
          static_cast<unsigned>(shape.raw(i)),
          static_cast<unsigned>(shape.expanded(stripe, i)),
          w / span,
          span,
          gram};
}

//: The same launch-wide zero extension follows all stripes, even the ones using fewer stages.
__host__ __device__ constexpr int zero_offset(const layout::Grid& grid) {
  return grid.shared - layout::kControl - layout::kDrain;
}

//: One shared panel per eight BF16 columns. The two matrix orientations read the same words.
__host__ __device__ constexpr ops::SmemAddr plane(ops::SmemAddr base, int rows, int step) {
  return base + step * rows * kLineBytes;
}

//: In interleaved MN-major order, leading advances eight token rows and stride advances eight channels.
__host__ __device__ constexpr ops::MatrixDescriptor derivative(ops::SmemAddr base, int half) {
  return ops::MatrixDescriptor::mn<0>(base / kLineBytes + half * Layout::kStepTokens,
                                      Layout::kCoreLines, kPanel);
}

__device__ __forceinline__ void signal(Signal& bar, bool first) {
  ops::warp_sync();
  if (first) ops::mbar_arrive(ops::smem_addr(&bar));
}
}  // namespace fsla::intra_backward::blackwell
