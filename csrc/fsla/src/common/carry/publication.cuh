// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Protect an image until all local and peer readers retire.
#pragma once

#include "common/resource/credit.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/tensor.cuh"
#include "plan/carry_layout.h"

namespace fsla::carry {

//: The last reader in each CTA returns a credit to every source. A source
//: observes its local free barrier before overwriting any destination.
struct ImageCredit {
  resource::Credit image;
  std::uint64_t retired;
  unsigned group, first_peer;

  __device__ void initialize(unsigned count, unsigned first, unsigned image_bytes,
                             unsigned workers) {
    group = count;
    first_peer = first;
    const auto readers = workers * plan::CarryBlock::kStreamWarps;
    image.initialize(plan::CarryBlock::kWorkers + unsigned(count > 1), count > 1 ? count : readers);
    ops::mbar_init(ops::smem_addr(&retired), readers);
    if (count > 1) ops::mbar_expect_bytes(ops::smem_addr(&image.ready), {image_bytes});
  }

  //: Forward publishes into retired fold storage. A receiver grants each
  //: sender permission after the worker join, even for the first image.
  __device__ void admit(unsigned visit, bool leader, unsigned lane, unsigned bytes) {
    const auto count = ops::warp_uniform(group);
    if (count == 1) return;
    const auto free = ops::smem_addr(&image.free);
    if (leader) {
      if (visit) ops::mbar_expect_bytes_if(ops::smem_addr(&image.ready), {bytes}, lane == 0);
      ops::warp_sync();
      const auto peer = first_peer + (lane & (count - 1));
      ops::mbar_arrive_peer_if(ops::peer_addr(free, peer), lane < count);
    }
    ops::mbar_wait_cluster(free, visit & 1);
  }

  __device__ void reserve(unsigned version) {
    ops::mbar_wait_cluster(ops::smem_addr(&image.free), version ^ 1);
  }

  __device__ void acquire(unsigned version) {
    ops::mbar_wait_cluster(ops::smem_addr(&image.ready), version);
    ops::cluster_async_fence();
  }

  __device__ void release(unsigned version, unsigned worker, unsigned lane, unsigned image_bytes) {
    ops::after_tensor_handoff();
    const unsigned count = ops::warp_uniform(group);
    const auto credit = count == 1 ? ops::smem_addr(&image.free) : ops::smem_addr(&retired);
    resource::Credit::release(credit, lane == 0);
    if (!worker && count > 1) {
      ops::mbar_wait_suspended(ops::smem_addr(&retired), version);

      //: Arm before granting reuse. The next send cannot precede the credit.
      ops::mbar_expect_bytes_if(ops::smem_addr(&image.ready), {image_bytes}, lane == 0);
      ops::warp_sync();
      const unsigned peer = first_peer + (lane & (count - 1));
      const auto addr = ops::peer_addr(ops::smem_addr(&image.free), peer);
      ops::mbar_arrive_peer_if(addr, lane < count);
    }
  }
};

}  // namespace fsla::carry
