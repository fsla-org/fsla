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

  __host__ __device__ constexpr bool fits(int needed) const {
    return outstanding < plan::CarryLayout::kHeaders && needed <= free;
  }

  __host__ __device__ constexpr void retire(int released) {
    free += released;
    --outstanding;
    oldest.advance();
  }

  __host__ __device__ constexpr void post(int used, int capacity) {
    cursor += used;
    if (cursor >= capacity) cursor -= capacity;
    free -= used;
    ++outstanding;
    producer.advance();
  }

  __device__ void reserve(plan::CarrySlot* slots, int needed) {
#pragma unroll 1
    while (ops::lane_any(!fits(needed))) {
      auto& front = slots[oldest.index()];
      oldest.wait(front.released);
      retire(ops::warp_uniform(front.units));
    }
  }
};

//: The issuer and all ranks see the same extent, even ranks without a stripe.
struct FrameExtent {
  unsigned steps;
  bool last;

  __host__ __device__ constexpr unsigned pack() const {
    return (steps << 24) | (static_cast<unsigned>(last) << 31);
  }

  __host__ __device__ static constexpr FrameExtent unpack(unsigned word) {
    return {(word >> 24) & 127, (word >> 31) != 0};
  }
};

//: One word for the rank that expands this stripe and, for a reader, drains it.
struct Stripe {
  unsigned row, start, count;

  __host__ __device__ constexpr unsigned pack() const {
    return row | (start << 10) | (count << 16);
  }

  __host__ __device__ static constexpr Stripe unpack(unsigned word) {
    return {word & 1023, (word >> 10) & 63, (word >> 16) & 255};
  }
};

//: Commands in FIFO order. A byte holds a 16-leaf line and a width of one to four payload units.
struct Command {
  unsigned row, units;

  __host__ __device__ constexpr unsigned pack() const { return (row >> 2) | (units - 1); }

  __host__ __device__ static constexpr Command next(unsigned commands) {
    return {(commands & 252u) << 2, (commands & 3u) + 1};
  }
};

//: A reservation has one descriptor per contributing tile and one word per physical rank.
template <bool Read>
struct Frame {
  unsigned units, steps, commands, length, stripe, previous;

  __host__ __device__ constexpr bool accepts(unsigned row, unsigned size, unsigned capacity) const {
    if constexpr (Read) return units + size <= kGroupWarps;
    return !units
           || (row > previous && (row >> 6) == (previous >> 6) && units + size <= capacity / 2);
  }

  __host__ __device__ constexpr void append(unsigned row, unsigned span, unsigned start,
                                            unsigned count, unsigned capacity, unsigned rank) {
    const unsigned size = Queue::units(count);
    const unsigned first = Read ? units : (row & 63) >> 4;
    const unsigned width = Read ? size : span >> 4;
    const unsigned offset = rank - first;
    if (offset < width) {
      unsigned unit = Read ? start + offset : start;
      if (unit >= capacity) unit -= capacity;
      const unsigned left = Read ? count - 16 * offset : count;
      stripe = Stripe{row, unit, Read && left > 16 ? 16 : left}.pack();
    }
    commands |= Command{row, size}.pack() << (8 * length);
    ++length;
    units += size;
    if (size > steps) steps = size;
    previous = row;
  }
};

struct Writers {
  Header a, b;
  int pending, stream;

  __host__ __device__ constexpr void begin(int writers) {
    pending = writers;
    stream = 0;
  }

  __host__ __device__ constexpr Header turn() const { return stream ? b : a; }

  __host__ __device__ constexpr void advance(bool last) {
    if (stream)
      b.advance();
    else
      a.advance();
    if (pending == 2) stream ^= 1;
    pending -= last;
  }
};

}  // namespace fsla::carry::blackwell
