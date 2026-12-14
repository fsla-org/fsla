// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Independently advancing headers and variable-length payloads (docs/guides/blackwell/carry.md).
#pragma once

#include "carry/blackwell/handoff.cuh"

namespace fsla::carry::blackwell {

struct Queue {
  Header producer, oldest;
  int outstanding, cursor, free;

  __host__ __device__ static constexpr int units(int count) {
    constexpr int kUnit = plan::CarryLayout::kUnit;
    return (static_cast<unsigned>(count) + kUnit - 1) / kUnit;
  }

  __host__ __device__ constexpr bool fits(int count) const {
    return outstanding < plan::CarryLayout::kHeaders && units(count) <= free;
  }

  __host__ __device__ constexpr void retire(int count) {
    free += units(count);
    --outstanding;
    oldest.advance();
  }

  __host__ __device__ constexpr void post(int count, int capacity) {
    cursor += units(count);
    if (cursor >= capacity) cursor -= capacity;
    free -= units(count);
    ++outstanding;
    producer.advance();
  }

  __device__ void reserve(plan::CarrySlot* slots, int count) {
#pragma unroll 1
    while (ops::lane_any(!fits(count))) {
      auto& front = slots[oldest.index()];
      oldest.wait(front.released);
      retire(ops::warp_uniform(front.count));
    }
  }
};

struct Writers {
  Header a, b;
  int pending, stream;

  __host__ __device__ constexpr void begin(int writers) {
    pending = (1 << writers) - 1;
    stream = 0;
  }

  __host__ __device__ constexpr void assign(int writers, unsigned span, unsigned rank) {
    begin(writers);
    if (FoldRanks::split(span, writers)) {
      stream = FoldRanks::stream(span, rank);
      pending = 1 << stream;
    }
  }

  __host__ __device__ constexpr Header turn() const { return stream ? b : a; }

  __host__ __device__ constexpr void advance(bool last) {
    if (stream)
      b.advance();
    else
      a.advance();
    if (last) pending &= ~(1 << stream);
    if (pending == 3)
      stream ^= 1;
    else
      stream = pending >> 1;
  }
};

}  // namespace fsla::carry::blackwell
