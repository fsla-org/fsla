// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One direction and one group of adjacent gradient owners per CTA.
#pragma once

#include "common/atoms/registers.cuh"
#include "intra_backward/blackwell/capture.cuh"
#include "intra_backward/blackwell/issue.cuh"

namespace fsla::intra_backward::blackwell {

inline constexpr int kThreads = kWarps * ops::kBallotLanes;
//: FIXED by the live coefficient fragments and the register pool of one CTA.
inline constexpr int kEntryRegisters = 128, kCoefficientRegisters = 160, kSupportRegisters = 96;
static_assert(kWorkers * kCoefficientRegisters + (kWarps - kWorkers) * kSupportRegisters
              == kWarps * kEntryRegisters);

template <class Bt, int Depth, int Widest, int Channels, class Retirement>
__device__ __forceinline__ void tile(const Arguments& args, int thread, int block,
                                     Retirement& retirement) {
  using S = Storage<Bt>;
  using Tiles = typename S::Tiles;
  constexpr bool kNarrow = Widest == Layout::kBlockDigits;
  const int warp = ops::warp_uniform(thread / ops::kBallotLanes);
  const int lane = thread % ops::kBallotLanes;
  auto& edges = *Tiles::template get<Controls>();
  const auto origin = S::origin();
  if (warp == kIssuer) ops::reserve_tensor<Layout::kColumns>(ops::smem_addr(&edges.tensor));
  if (thread < kStages) {
    const auto& stripe = args.grid.stripes[args.grid.work(block, args.divisors).stripe];
    edges.initialize(thread, stripe, Depth > 1 || stripe.value);
  }
  const int bytes = zero_offset(args.grid);
  if (thread < S::kZeros / kLineBytes)
    ops::store_shared_vec16(origin + bytes + thread * kLineBytes, {});
  ops::mbar_init_fence();
  ops::async_fence();
  ops::rendezvous();
  const auto base = static_cast<unsigned>(ops::warp_uniform(static_cast<int>(edges.tensor)));

  if (warp < kWorkers) {
    ops::registers_up<kCoefficientRegisters>();
    const auto job = Walk::open(args, block, origin, base);
    Capture<Depth, kNarrow>{job, edges, warp % kDrainWarps, warp / kDrainWarps, lane}.run();
  } else {
    ops::registers_down<kSupportRegisters>();
    const auto job = Walk::open(args, block, origin, base);
    if (warp < kIssuer) {
      const int quarter = warp - kWorkers;
      Owner<Depth, kNarrow>{job, edges, quarter, lane}.run();
      ops::mbar_wait_suspended(ops::smem_addr(&edges.output), 0);
      ops::after_tensor_handoff();
      retirement.drain(job, quarter, lane);
    } else if (warp == kIssuer) {
      Issue<Depth, Widest, Channels>{job, edges, ops::elect_issuer()}.scores();
    } else if (warp == kCopy) {
      Supply<Depth, Widest>{job, edges, ops::elect_issuer()}.run();
    } else if (warp == kConvert) {
      Convert<Depth, kNarrow>{job, edges, lane}.run();
    } else {
      Issue<Depth, Widest, Channels>{job, edges, ops::elect_issuer()}.derivatives();
    }
  }
  ops::rendezvous();
  if (warp == kIssuer) ops::release_tensor<Layout::kColumns>(base);
}
}  // namespace fsla::intra_backward::blackwell
