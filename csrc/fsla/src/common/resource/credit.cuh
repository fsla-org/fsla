// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Separate publication and reuse edges for ordered groups of warps.
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "common/atoms/barrier.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"

namespace fsla::resource {

struct Credit {
  std::uint64_t ready, free;

  __device__ __forceinline__ static void publish(ops::SmemAddr address, unsigned lane) {
    ops::publish_fence();
    ops::warp_sync();
    ops::mbar_arrive_if(address, lane == 0);
  }

  __device__ void initialize(unsigned writers, unsigned readers) {
    ops::mbar_init(ops::smem_addr(&ready), writers);
    ops::mbar_init(ops::smem_addr(&free), readers);
  }
};

//: One ordered cohort of writer warps and reader warps per generation. The caller
//: assigns generations in shard order. The same participants advance once per turn.
//: For changing participants, order admission separately before parity can wrap.
template <class T>
struct ResourceSlot {
  static_assert(std::is_standard_layout_v<T>);
  T storage;
  Credit credit;

  __host__ __device__ static constexpr ops::SmemAddr ready(ops::SmemAddr base) {
    return base + offsetof(ResourceSlot, credit) + offsetof(Credit, ready);
  }

  __host__ __device__ static constexpr ops::SmemAddr free(ops::SmemAddr base) {
    return base + offsetof(ResourceSlot, credit) + offsetof(Credit, free);
  }

  __device__ static void reserve(ops::SmemAddr base, unsigned parity) {
    ops::mbar_wait_suspended(free(base), parity ^ 1);
  }

  __device__ static void publish(ops::SmemAddr base, unsigned lane) {
    Credit::publish(ready(base), lane);
  }

  __device__ static void acquire(ops::SmemAddr base, unsigned parity) {
    ops::mbar_wait_suspended(ready(base), parity);
  }

  __device__ static void release(ops::SmemAddr base, bool elected) {
    ops::warp_sync();
    ops::mbar_arrive_if(free(base), elected);
  }
};

}  // namespace fsla::resource
