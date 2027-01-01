// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Owner routing stays in TMEM for the sweep, with two credited replacements on oversized stripes.
#pragma once

#include "intra_backward/blackwell/supply.cuh"

namespace fsla::intra_backward::blackwell {

__device__ __forceinline__ ops::TensorAddress lane_column(unsigned base, int quarter, int column) {
  return {base + (static_cast<unsigned>(quarter * ops::kBallotLanes) << 16) + column};
}

template <int kDepth, bool Narrow>
struct Owner {
  const Walk& job;
  Handoffs& edges;
  int quarter, lane;

  struct Row {
    uint4 lo, hi;
    int index;
  };

  __device__ void store(int n, const Row& row) const {
    const auto x = Narrow ? expand(row.lo.x, row.lo.y) : row.lo;
    const auto y = Narrow ? expand(row.lo.z, row.lo.w) : row.hi;
    ops::TensorWords8 words{{x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w}};
    ops::write_tensor_words(lane_column(job.tensor, quarter, job.input(n, row.index)), words);
  }

  //: The next line is issued before the previous line's store. Only the short owner tail has vacant rows.
  template <bool Stream>
  __device__ void bring(int n, int term, resource::Visit<Layout::kSwapSlots>& swap) const {
    const int token = job.owned(n) + quarter * ops::kBallotLanes + lane;
    const bool live = token < job.args.logical;
    const auto& routes = job.stripe.query ? job.args.read : job.args.write;
    const auto source = job.plane(term, job.stripe.query) * job.args.tokens + (live ? token : 0);
    int ordinal = term * job.family.input_step;
    Row previous{};
    bool held = false;

    auto put = [&](const Row& line) {
      if constexpr (Stream) {
        auto& credit = edges.swap[swap.stage()];
        credit.reserve(swap.parity());
        ops::after_tensor_handoff();
        store(n, line);
        ops::tensor_writes_done();
        ops::before_tensor_handoff();
        signal(credit.ready, !lane);
        swap.advance();
      } else
        store(n, line);
    };
#pragma unroll
    for (int l = 0; l < kDepth; ++l) {
      if (job.stripe.gram(l)) {
        const int width = job.family.levels[l].width;
        const auto* row = static_cast<const std::uint8_t*>(
            ops::gather_wide_here(routes.digits[l], source, width));
#pragma unroll 1
        for (int i = 0; i < width; i += Layout::kSliceDigits, ++ordinal) {
          if ((ordinal >= job.stripe.resident()) == Stream) {
            const auto* first = row + i;
            const uint4 low = live ? ops::load_vec16(first) : uint4{};
            const uint4 high = live && width > Layout::kBlockDigits
                                   ? ops::load_vec16(first + kLineBytes)
                                   : uint4{};
            if (held) put(previous);
            previous = {low, high,
                        Stream ? job.stripe.resident() + static_cast<int>(swap.stage()) : ordinal};
            held = true;
          }
        }
      }
    }
    if (held) put(previous);
  }

  __device__ void run() const {
    resource::Visit<Layout::kSwapSlots> swap{};
#pragma unroll 1
    for (int n = 0; n < job.work.owners; ++n) {
#pragma unroll 1
      for (int t = 0; t < (job.stripe.query ? job.stripe.terms : 1); ++t) bring<false>(n, t, swap);
    }
    ops::tensor_writes_done();
    ops::before_tensor_handoff();
    signal(edges.owner_rows, !lane);
    if (job.stripe.swapped) job.each([&](const Item& at) { bring<true>(at.owner, at.term, swap); });
  }
};
}  // namespace fsla::intra_backward::blackwell
