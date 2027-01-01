// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Protect an image until all local and peer readers retire.
#pragma once

#include "common/resource/credit.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/tensor.cuh"
#include "plan/carry_layout.h"

namespace fsla::carry {

//: Each receiver arms its local image before granting permission to all sources.
struct ImageCredit {
  resource::Credit image;
  unsigned group, first_peer;

  __device__ void initialize(unsigned count, unsigned first, unsigned image_bytes) {
    group = count;
    first_peer = first;
    image.initialize(plan::CarryBlock::kWorkers + unsigned(count > 1), count);
    if (count > 1) ops::mbar_expect_bytes(ops::smem_addr(&image.ready), {image_bytes});
  }

  //: Each pass publishes into retired fold storage. A receiver grants each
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

  __device__ void acquire(unsigned version) {
    ops::mbar_wait_cluster(ops::smem_addr(&image.ready), version);
    ops::cluster_async_fence();
  }
};

}  // namespace fsla::carry
