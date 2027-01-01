// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Fold batch ownership is independent of the number of contributing tokens.
#pragma once

#include "common/carry/fold.cuh"
#include "common/carry/pages.cuh"

namespace fsla::carry {

struct FoldProgram {
  FoldGeometry geometry;
  unsigned batch;
  uint4 origins;
  unsigned term = 0;

  __host__ __device__ constexpr unsigned length(uint4 counts, unsigned rank) const {
    return rank < geometry.banks && geometry.banks * batch + rank < geometry.fragments
               ? member(counts, rank >> geometry.fan_bits)
               : 0;
  }

  __host__ __device__ constexpr FoldRun run(uint4 counts, unsigned first, unsigned span) const {
    return {batch,
            first,
            span,
            length(counts, 0) | (length(counts, 1) << 16),
            length(counts, 2) | (length(counts, 3) << 16),
            term};
  }

  __device__ void emit(PageWriter& writer, const IdStage& ids, uint4 counts, unsigned origin,
                       unsigned start, unsigned width, unsigned extent) const {
    const auto shift = geometry.lists_log();
    const auto source = writer.lane & (geometry.lists() - 1);
    const auto n = member(counts, source);
    const unsigned stop = (extent + 15) >> 4;
    const unsigned capacity = InstructionBatch::kPackets >> shift;
#pragma unroll 1
    for (unsigned at = 0; at < stop; at += capacity) {
      const auto span = min(stop - at, capacity);
      const auto column = writer.lane >> shift;
      const auto offset = (at + column) * 16;
      const bool live = (source < width) & (column < span) & (n != plan::CarryBlock::kWindow)
                        & (start + offset < n);
      writer.deliver(ids, {run(counts, (start >> 4) + at, span).encode(origin), origins}, 1,
                     IdStage::base(source, width) + offset, live, writer.lane);
    }
  }
};
}  // namespace fsla::carry
