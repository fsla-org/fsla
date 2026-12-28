// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Keyed shared storage with separate producer and consumer arrivals.
#pragma once

#include <cstdint>

#include "common/atoms/barrier.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"

namespace fsla::carry::blackwell {

//: Storage assignment only. The owner of each resource defines its readers,
//: its generation and the point at which a previous use has finished.
__host__ __device__ constexpr unsigned shard_index(unsigned key, unsigned count) {
  return key % count;
}

template <class Slot, unsigned Count>
struct Shards {
  static_assert(Count > 0);
  Slot slots[Count];

  __host__ __device__ constexpr Slot& operator[](unsigned key) {
    return slots[shard_index(key, Count)];
  }
};

//: Each physical lane has its own completion epochs, independent of page boundaries.
template <unsigned Depth>
struct Stages {
  static_assert(Depth == 1 || Depth == 2);

  __host__ __device__ static constexpr unsigned stage(unsigned visit) { return visit % Depth; }

  __host__ __device__ static constexpr unsigned parity(unsigned visit) { return visit / Depth % 2; }
};

//: Prime the next stream before using the other head. A close is permanent
//: for this phase. Only the second head can survive the loop back edge.
struct StreamPair {
  template <class Prime, class Execute>
  __host__ __device__ static void run(Prime prime, Execute execute) {
    bool first_open = true, second_open = true, second_ready = false;
#pragma unroll 1
    do {
      if (first_open) first_open = prime(0);
      if (second_ready) execute(1);
      if (second_open) second_open = prime(1);
      if (first_open) execute(0);
      second_ready = second_open;
    } while (first_open || second_open);
  }
};

struct Ready {
  std::uint64_t value;

  __device__ void acquire(unsigned generation) {
    ops::mbar_wait_suspended(ops::smem_addr(&value), generation);
  }

  __device__ void publish(unsigned lane) {
    ops::publish_fence();
    ops::warp_sync();
    ops::mbar_arrive_if(ops::smem_addr(&value), lane == 0);
  }
};

struct Credit {
  Ready ready;
  std::uint64_t free;

  __device__ void initialize(unsigned writers, unsigned readers) {
    ops::mbar_init(ops::smem_addr(&ready), writers);
    ops::mbar_init(ops::smem_addr(&free), readers);
  }

  __device__ void reserve(unsigned generation) {
    ops::mbar_wait_suspended(ops::smem_addr(&free), generation ^ 1);
  }

  __device__ void release(unsigned lane, unsigned weight) {
    ops::warp_sync();
    ops::mbar_arrive_if(ops::smem_addr(&free), lane < weight);
  }
};

//: One ordered cohort of writer warps and reader warps per generation. The caller
//: assigns generations in shard order. The same participants advance once per turn.
//: For changing participants, separately order admission before parity can wrap.
//: A key selects storage, never a turn to write.
template <class T>
struct ResourceSlot {
  T storage;
  Credit credit;

  __device__ T& reserve(unsigned generation) {
    credit.reserve(generation);
    return storage;
  }

  __device__ void release(unsigned lane, unsigned weight) { credit.release(lane, weight); }
};

//: Each physical stage has its own visit parity. A close occupies one slot.
template <unsigned Depth>
struct Visit {
  static_assert(Depth > 0);
  unsigned index = 0;

  __host__ __device__ constexpr unsigned stage() const { return index % Depth; }

  __host__ __device__ constexpr unsigned parity() const { return index / Depth; }

  __host__ __device__ constexpr void advance() { index = (index + 1) % (2 * Depth); }
};

template <class T, unsigned Count, unsigned Depth>
struct SharedResource {
  ResourceSlot<T> slots[Count][Depth];

  __device__ void initialize(unsigned thread, unsigned writers, unsigned readers) {
    if (thread < Count * Depth)
      slots[thread / Depth][thread % Depth].credit.initialize(writers, readers);
  }

  __host__ __device__ ResourceSlot<T>& at(unsigned owner, Visit<Depth> visit) {
    return slots[owner][visit.stage()];
  }
};

}  // namespace fsla::carry::blackwell
