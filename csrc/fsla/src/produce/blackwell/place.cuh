// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A producer CTA's sequence, write head and token blocks (docs/specs/kernels/producer/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include "plan/produce_layout.h"
#include "produce/blackwell/launch.cuh"

namespace fsla::produce::blackwell {

//: The CTAs run by head group, then sequence, then pair of token blocks, then head.
struct Place {
  int batch, head, token, live;

  __host__ __device__ static constexpr Place of(const Arguments& args, unsigned block) {
    const unsigned group = args.full.quotient(block);
    const unsigned within = block - group * args.full.value;
    const unsigned first = group * args.group.value;
    const Divisor heads = args.heads - first < args.group.value ? args.last : args.group;
    const unsigned row = heads.quotient(within);
    const unsigned batch = args.pair.quotient(row);
    const int token =
        static_cast<int>(row - batch * args.pair.value) * Layout::kMaxBlocks * Layout::kBlockTokens;
    return {static_cast<int>(batch), static_cast<int>(first + within - row * heads.value), token,
            1 + (token + Layout::kBlockTokens < args.tokens)};
  }

  __host__ __device__ static constexpr unsigned blocks(const Arguments& args) {
    return static_cast<unsigned>(args.ctas);
  }
};

}  // namespace fsla::produce::blackwell
