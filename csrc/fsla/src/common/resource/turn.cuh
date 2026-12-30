// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Alternating ownership of a tensor result by two groups of warps.
#pragma once

#include <cstdint>

#include "common/atoms/barrier.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"

namespace fsla::resource {

//: One release per warp. When a group runs out of work, a single warp
//: supplies its remaining arrivals until both sides have closed.
template <unsigned Warps>
struct TensorTurn {
  static_assert(Warps > 0 && Warps <= ops::kBallotLanes);
  std::uint64_t barrier;
  unsigned closed;

  struct Pass {
    unsigned next;
    bool signal, finished;
  };

  __host__ __device__ static constexpr Pass close(unsigned side, unsigned state) {
    if (!side) return state == 2 ? Pass{0, false, true} : Pass{1, true, false};
    return state == 1 ? Pass{2, true, true} : Pass{0, true, false};
  }

  __device__ void initialize() {
    closed = 0;
    ops::mbar_init(ops::smem_addr(&barrier), Warps);
  }

  __device__ static void acquire(ops::SmemAddr gate, unsigned previous) {
    ops::mbar_wait_suspended(gate, previous);
    ops::after_tensor_handoff();
  }

  __device__ static void release(ops::SmemAddr gate, unsigned lane) {
    ops::warp_sync();
    ops::mbar_arrive_if(gate, lane == 0);
  }

  //: All prior real turns have been released before the team's close
  //: rendezvous. One warp can supply all arrivals for an empty turn.
  __device__ void finish(unsigned side, unsigned lane) {
    const auto gate = ops::smem_addr(&barrier);
    const auto word = ops::smem_addr(&closed);
#pragma unroll 1
    for (;;) {
      acquire(gate, side ^ 1);
      const auto state = ops::warp_uniform(ops::load_shared_u32_if(word, lane == 0));
      const auto pass = close(side, state);
      ops::store_shared_u32_if(word, pass.next, lane == 0);
      ops::warp_sync();
      if (pass.signal) ops::mbar_arrive_if(gate, lane < Warps);
      if (pass.finished) return;
    }
  }
};

}  // namespace fsla::resource
