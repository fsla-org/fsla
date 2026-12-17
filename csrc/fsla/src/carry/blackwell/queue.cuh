// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One fixed reservation per destination chunk (docs/guides/blackwell/carry.md).
#pragma once

#include "carry/blackwell/handoff.cuh"

namespace fsla::carry::blackwell {

//: Each header owns one whole generation of the value and ID storage.
struct Queue {
  Header producer;
  unsigned cursor, width;

  __host__ __device__ static constexpr Queue make(unsigned width) { return {{}, 0, width}; }

  __device__ void reserve(plan::CarrySlot* slots) const {
    producer.acquire(slots[producer.index()].released);
  }

  __host__ __device__ constexpr void advance() {
    producer.advance();
    cursor = producer.index() * width;
  }
};

//: At least two whole reservations per owner. Shrink K before splitting a destination.
struct Destination {
  //: FIXED by the smallest fold MMA destination.
  static constexpr unsigned kRows = 64;
  unsigned lists, units;

  __host__ __device__ static constexpr Destination make(unsigned run, unsigned capacity) {
    const unsigned groups = capacity >= 8 ? 4 : (capacity >= 4 ? 2 : 1);
    const unsigned lists = run < groups ? run : groups;
    return {lists, capacity >= 4 * lists ? 2u : 1u};
  }

  __host__ __device__ constexpr unsigned width() const { return lists * units; }
};

//: A 64-aligned destination leaves six low bits for the slot and stream.
struct Stripe {
  //: FIXED by bits 16–21 of the packed stripe tag, holding counts from zero through 32.
  static constexpr unsigned kCountMask = 63u;
  unsigned row, start, count;
  bool last, more;
  unsigned stream;

  __host__ __device__ constexpr unsigned pack() const {
    return row | start | (stream << 4) | (count << 16) | (static_cast<unsigned>(more) << 30)
           | (static_cast<unsigned>(last) << 31);
  }

  __host__ __device__ static constexpr Stripe unpack(unsigned word,
                                                     unsigned count_mask = kCountMask) {
    return {word & 960,
            word & 15,
            (word >> 16) & count_mask,
            bool(word >> 31),
            bool(word & (1u << 30)),
            (word >> 4) & 1};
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

  __host__ __device__ constexpr void advance(bool last, bool more) {
    if (stream)
      b.advance();
    else
      a.advance();
    if (!more && pending == 2) stream ^= 1;
    pending -= last;
  }
};

}  // namespace fsla::carry::blackwell
