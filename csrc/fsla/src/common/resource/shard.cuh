// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Map owner keys to storage independently of admission and completion.
#pragma once

#include <cuda_runtime.h>

namespace fsla::resource {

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

}  // namespace fsla::resource
