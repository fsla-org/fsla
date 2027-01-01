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

  __device__ static void values(const FoldRun& run, const FoldIssue& mma, unsigned first,
                                bool issuer) {
    const auto operand = ops::MatrixDescriptor::mn<0>(mma.panel, 0, 32);
    const unsigned a = run.length(0) > first ? 0u : ~0u;
    const unsigned b = run.length(1) > first ? 0u : ~0u;
    const auto mask = make_uint4(a, b, Banks == 2 ? a : ~0u, Banks == 2 ? b : ~0u);
    ops::accumulate_sparse({mma.dest}, {mma.input}, operand, {mma.base + FoldTiles::kState},
                           {mma.value}, mask, issuer & (Banks == 2 || (a & b) == 0));
    if constexpr (Banks == 4) {
      const unsigned c = run.length(2) > first ? 0u : ~0u;
      const unsigned d = run.length(3) > first ? 0u : ~0u;
      const auto second = ops::MatrixDescriptor::mn<0>(mma.second, 0, 32);
      ops::accumulate_sparse({mma.dest}, {mma.input}, second, {mma.base + FoldTiles::kState},
                             {mma.value}, make_uint4(~0u, ~0u, c, d), issuer & ((c & d) == 0));
    }
  }

  //: At most two mass steps. The 64-channel share has two banks.
  //: The 32-channel share has a fragment of at most 64 leaves.
  template <bool Signed>
  __device__ void issue(const FoldRun& run, unsigned first, unsigned slice, bool issuer) const {
    //: A two-bank run covers at least one bank in every emitted round.
    values(run, *this, first, issuer);
    if (slice == 0) {
      static_for<2>([&](auto m) {
        if (m && steps < 2) return;
        const auto a = ops::MatrixDescriptor::mn<0>(panel + 16 * m, 0, stride);
        const auto b = ops::MatrixDescriptor::mn<0>(
            selectors + 16 * (Signed ? unsigned(m) : MassCell::selector(m)), 0, 16);
        ops::tensor_mma_shared({base + (Signed ? mass_slot : FoldTiles::mass_column(mass_slot))}, a,
                               b, {mass}, true, issuer);
      });
    }
  }
};

}  // namespace fsla::carry
