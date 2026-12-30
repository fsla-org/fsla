// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Per-shard stage and generation for fixed and runtime ring depths.
#pragma once

#include <cuda_runtime.h>

#include <limits>

namespace fsla::resource {

template <unsigned Depth>
struct Stages {
  static_assert(Depth > 0);

  __host__ __device__ static constexpr unsigned stage(unsigned visit) { return visit % Depth; }

  __host__ __device__ static constexpr unsigned parity(unsigned visit) { return visit / Depth % 2; }
};

//: Wrap the cursor after two complete laps.
template <unsigned Depth>
struct Visit {
  static_assert(Depth > 0 && Depth <= std::numeric_limits<unsigned>::max() / 2);
  unsigned index = 0;

  __host__ __device__ constexpr unsigned stage() const { return Stages<Depth>::stage(index); }

  __host__ __device__ constexpr unsigned parity() const { return index / Depth; }

  __host__ __device__ constexpr void advance() { index = (index + 1) % (2 * Depth); }
};

//: A runtime depth stays positive and fixed while the ring is live.
//: Count laps so a producer can distinguish initial fill from later reuse.
struct Ring {
  unsigned index = 0, lap = 0;

  __host__ __device__ constexpr unsigned stage() const { return index; }

  __host__ __device__ constexpr unsigned parity() const { return lap & 1; }

  __host__ __device__ constexpr void advance(unsigned depth) {
    if (++index == depth) {
      index = 0;
      ++lap;
    }
  }
};

}  // namespace fsla::resource
