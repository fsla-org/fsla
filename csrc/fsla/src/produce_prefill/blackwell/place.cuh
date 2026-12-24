// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A producer CTA's sequence, write head and run of token blocks (docs/specs/kernels/producer/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include "plan/produce_layout.h"
#include "produce_prefill/blackwell/launch.cuh"

namespace fsla::produce_prefill::blackwell {

//: A pair of token blocks of a CTA's run.
struct Place {
  int batch, head, token, live;
};

//: A CTA's run: a sequence's write head over consecutive pairs of token blocks. The CTAs run by head group, then
//: sequence, then run, then head.
struct Run {
  int batch, head, first, pairs;

  __host__ __device__ static constexpr Run of(const Arguments& args, unsigned block) {
    const unsigned group = args.full.quotient(block);
    const unsigned within = block - group * args.full.value;
    const unsigned first = group * args.group.value;
    const Divisor heads = args.heads - first < args.group.value ? args.last : args.group;
    const unsigned row = heads.quotient(within);
    const unsigned batch = args.run.quotient(row);
    const int run = static_cast<int>(row - batch * args.run.value);
    const int longer = run < args.long_runs ? run : args.long_runs;
    return {static_cast<int>(batch), static_cast<int>(first + within - row * heads.value),
            run * args.run_pairs + longer, args.run_pairs + (run < args.long_runs ? 1 : 0)};
  }

  //: The run's `index`th step of one or two blocks: its first token and its live blocks.
  __host__ __device__ constexpr Place pair(const Arguments& args, int index) const {
    const int token = (first + index) * args.blocks * Layout::kBlockTokens;
    const bool second = args.blocks > 1 && token + Layout::kBlockTokens < args.tokens;
    return {batch, head, token, 1 + (second ? 1 : 0)};
  }

  __host__ __device__ static constexpr unsigned blocks(const Arguments& args) {
    return static_cast<unsigned>(args.ctas);
  }
};

}  // namespace fsla::produce_prefill::blackwell
