// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A supply lane: a ring's stages refilled as they are released (docs/guides/blackwell/intra.md#a-supply-lanes-order).
#pragma once

#include "intra/blackwell/walk.cuh"

namespace fsla::intra::blackwell {

struct Supply {
  Handoffs& edges;
  bool lead;

  __device__ __forceinline__ void run(unsigned first, unsigned depth, int stages) const {
    Ring ring{};
#pragma unroll 1
    for (int n = 0; n < stages; ++n) {
      Turn{ring.lap}.acquire(released(edges, first + ring.index));
      arrive(ready(edges, first + ring.index), lead);
      ring.advance(depth);
    }
  }
};

}  // namespace fsla::intra::blackwell
