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

//: A CTA-local barrier pair for fixed participants. One ordered visit
//: per shard and stage. The payload can have a separate address space.
struct Credit {
  std::uint64_t ready, free;

  __device__ void initialize(unsigned writers, unsigned readers) {
    ops::mbar_init(ops::smem_addr(&ready), writers);
    ops::mbar_init(ops::smem_addr(&free), readers);
  }

  __device__ void reserve(unsigned parity) const { reserve(ops::smem_addr(&free), parity); }

  __device__ void publish(unsigned lane) const { publish(ops::smem_addr(&ready), lane); }

  __device__ void acquire(unsigned parity) const { acquire(ops::smem_addr(&ready), parity); }

  __device__ void release(bool elected) const { release(ops::smem_addr(&free), elected); }

  //: Use an already bound barrier address when the caller carries offsets.
  __device__ static void reserve(ops::SmemAddr free_address, unsigned parity) {
    ops::mbar_wait_suspended(free_address, parity ^ 1);
  }

  __device__ __forceinline__ static void publish(ops::SmemAddr ready_address, unsigned lane) {
    ops::publish_fence();
    ops::warp_sync();
    ops::mbar_arrive_if(ready_address, lane == 0);
  }

  __device__ static void acquire(ops::SmemAddr ready_address, unsigned parity) {
    ops::mbar_wait_suspended(ready_address, parity);
  }

  __device__ static void release(ops::SmemAddr free_address, bool elected) {
    ops::warp_sync();
    ops::mbar_arrive_if(free_address, elected);
  }
};

//: A colocated payload and credit. Only the two address calculations
//: depend on the payload layout.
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
    Credit::reserve(free(base), parity);
  }

  __device__ static void publish(ops::SmemAddr base, unsigned lane) {
    Credit::publish(ready(base), lane);
  }

  __device__ static void acquire(ops::SmemAddr base, unsigned parity) {
    Credit::acquire(ready(base), parity);
  }

  __device__ static void release(ops::SmemAddr base, bool elected) {
    Credit::release(free(base), elected);
  }
};

}  // namespace fsla::resource
