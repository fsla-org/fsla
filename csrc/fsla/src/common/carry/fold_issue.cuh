// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One issuer updates the value interval and the selector mass from the same panels.
#pragma once

#include "common/carry/fold_tiles.cuh"
#include "common/carry/state_map.cuh"
#include "common/atoms/mma.cuh"

namespace fsla::carry {

//: Panel origins and mass geometry are fixed through the run. Only packet
//: validity and the mass substep change the issue operands.
template <unsigned Banks>
struct FoldIssue {
  unsigned base, dest, value, input, panel, second, mass, selectors, steps, stride;
  unsigned mass_slot;

  __device__ static FoldIssue bind(const plan::CarryRoute& route, unsigned destination,
                                   unsigned tensor, unsigned input, unsigned panel,
                                   unsigned selectors) {
    const unsigned n = route.fragment;
    const auto panel_line = ops::MatrixDescriptor::local_line(panel);
    const auto selector_line = ops::MatrixDescriptor::local_line(selectors);
    const auto mass_rows = n == 16 ? 64u : 128u;
    const auto value = ops::TensorInstruction::bf16_shared(n, 128).value | 4u | (1u << 16);
    return {tensor,
            tensor + n * destination,
            value,
            input,
            panel_line,
            panel_line + 4 * n,
            ops::TensorInstruction::bf16_shared(8, mass_rows).value | (3u << 15),
            selector_line + 16 * (destination / 4),
            max(1u, min(Banks, n / 32)),
            n < 64 ? 16u : 32u,
            destination % plan::CarryBlock::kSchedulers};
  }

  //: @region fold_issue
  template <bool Reverse = false>
  __device__ static void accumulate(const FoldRun& run, const FoldIssue& mma, unsigned first,
                                    ops::SmemAddr completion, unsigned slice, bool issuer) {
    const auto operand = ops::MatrixDescriptor::mn<0>(mma.panel, 8, 32);
    const unsigned a = run.length(0) > first ? 0u : ~0u;
    const unsigned b = run.length(1) > first ? 0u : ~0u;
    const auto mask = make_uint4(a, b, Banks == 2 ? a : ~0u, Banks == 2 ? b : ~0u);
    ops::accumulate_sparse({mma.dest}, {mma.input}, operand, {mma.base + FoldTiles::kState},
                           {mma.value}, mask, issuer & ((a & b) == 0));
    if constexpr (Banks == 4) {
      const unsigned c = run.length(2) > first ? 0u : ~0u;
      const unsigned d = run.length(3) > first ? 0u : ~0u;
      const auto second = ops::MatrixDescriptor::mn<0>(mma.second, 8, 32);
      ops::accumulate_sparse({mma.dest}, {mma.input}, second, {mma.base + FoldTiles::kState},
                             {mma.value}, make_uint4(~0u, ~0u, c, d), issuer & ((c & d) == 0));
    }
    if (slice == 0) {
#pragma unroll 1
      for (unsigned m = 0; m < mma.steps; ++m) {
        const auto a =
            ops::MatrixDescriptor::mn<0>(mma.panel + 16 * (m % 2) + 512 * (m / 2), 8, mma.stride);
        const auto b = ops::MatrixDescriptor::mn<0>(
            mma.selectors + 16 * (Reverse ? m : MassCell::selector(m)), 8, 16);
        ops::tensor_mma_shared(
            {mma.base + (Reverse ? mma.mass_slot : FoldTiles::mass_column(mma.mass_slot))}, a, b,
            {mma.mass}, true, issuer);
      }
    }
    ops::commit_tensor(completion, issuer);
  }
};

}  // namespace fsla::carry
