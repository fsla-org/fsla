// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Per-shard stage and generation for fixed and runtime ring depths.
#pragma once

#include <cuda_runtime.h>

#include <bit>
#include <type_traits>

namespace fsla::resource {

template <unsigned Depth>
struct Stages {
  static_assert(Depth > 0);

  __host__ __device__ static constexpr unsigned stage(unsigned visit) { return visit % Depth; }

  __host__ __device__ static constexpr unsigned parity(unsigned visit) { return visit / Depth % 2; }
};

//: A power-of-two ring packs parity above the stage bits. Other depths
//: keep them separate so a lookahead needs no integer division.
template <unsigned Depth>
struct Visit {
  static_assert(Depth > 0);
  static constexpr bool kPacked = std::has_single_bit(Depth);

  struct Position {
    unsigned slot, phase;
  };

  std::conditional_t<kPacked, unsigned, Position> position{};

  __host__ __device__ constexpr unsigned stage() const {
    if constexpr (kPacked)
      return Stages<Depth>::stage(position);
    else
      return position.slot;
  }

  __host__ __device__ constexpr unsigned parity() const {
    if constexpr (kPacked)
      return position / Depth;
    else
      return position.phase;
  }

  [[nodiscard]] __host__ __device__ constexpr Visit next() const {
    if constexpr (kPacked) {
      return {(position + 1) & (2 * Depth - 1)};
    } else {
      const bool wrap = position.slot + 1 == Depth;
      return {{wrap ? 0 : position.slot + 1, position.phase ^ unsigned(wrap)}};
    }
  }

  __host__ __device__ constexpr void advance() { *this = next(); }
};

//: A runtime depth stays positive and fixed while the ring is live.
//: Count laps so a producer can distinguish initial fill from later reuse.
struct Ring {
  unsigned index = 0, lap = 0;

  __host__ __device__ constexpr unsigned stage() const { return index; }

  __host__ __device__ constexpr unsigned parity() const { return lap & 1; }

  [[nodiscard]] __host__ __device__ constexpr Ring next(unsigned depth) const {
    const bool wrap = index + 1 == depth;
    return {wrap ? 0 : index + 1, lap + wrap};
  }

  __host__ __device__ constexpr void advance(unsigned depth) { *this = next(depth); }
};

}  // namespace fsla::resource
