// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Eight warps drain independent rings of joint rows (docs/guides/blackwell/readout.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/select.cuh"
#include "common/stamp_rows.cuh"
#include "readout/blackwell/launch.cuh"
#include "readout/blackwell/normalize.cuh"
#include "readout/blackwell/storage.cuh"

namespace fsla::readout::blackwell {

struct Stage {
  Slot* slot;
  ops::SmemAddr ready;

  __device__ __forceinline__ void issue(const Arguments& args, Run run, bool lead) const {
    const unsigned num = run.rows * args.walk.groups.size * kPiece * sizeof(float);
    const unsigned den = run.rows * sizeof(float);
    ops::mbar_expect_bytes_if(ready, {num + den}, lead);
    const auto at = std::uint64_t{run.input} * (args.walk.groups.size * kPiece);
    ops::stage_bulk_if(ops::smem_addr(slot->num), args.num + at, {num}, ready, lead);
    ops::stage_bulk_if(ops::smem_addr(slot->den), args.den + run.input, {den}, ready, lead);
  }
};

struct Ring {
  Slot* slots;
  std::uint64_t* barriers;

  __device__ __forceinline__ Stage at(unsigned slot) const {
    return {slots + slot, ops::smem_addr(barriers + slot)};
  }
};

template <int kCc, int Stamp>
__global__ __launch_bounds__(kThreads, 1) void readout_kernel(
    const __grid_constant__ Arguments args) {
  using S = Storage<arch::BuildTag<arch::Build{kCc}>>;
  using Tiles = typename S::Tiles;
  static_assert(Stamp == 0);

  //: @region entry
  const unsigned thread = threadIdx.x;
  const unsigned warp = ops::warp_uniform(thread / ops::kBallotLanes);
  const unsigned lane = thread % ops::kBallotLanes;
  const unsigned block = blockIdx.x;
  const Walk& walk = args.walk;
  const unsigned first = walk.cut(block) + warp;
  const unsigned end = walk.cut(block + 1);
  if (first >= end) return;
  const unsigned base = warp * S::kDepth;
  const Ring ring{Tiles::template get<Slots>() + base, Tiles::template get<Barriers>() + base};
  if (lane < S::kDepth) ops::mbar_init(ring.at(lane).ready, 1);
  ops::async_fence();
  ops::warp_sync();

  //: @region prime
  const bool lead = ops::elect_issuer();
#pragma unroll 1
  for (unsigned s = 0; s < S::kDepth && first + s * kWarps < end; ++s) {
    ring.at(s).issue(args, walk.run(first + s * kWarps), lead);
  }

  //: @region readout
  unsigned slot = 0, parity = 0;
  const Piece start = walk.start(lane);
  const bool high = Slot::high_first(lane);
  Trip held{};
  bool prefetched = false;
#pragma unroll 1
  for (unsigned i = first; i < end; i += kWarps) {
    const Stage current = ring.at(slot);
    const Run run = walk.run(i);
    if (!prefetched) {
      ops::mbar_wait_suspended(current.ready, parity);
      held = load(*current.slot, lane, start.row, high);
    }
    Piece piece = start;
    const unsigned pieces = run.rows * walk.groups.size;
    //: Rotate two load banks. Only the final trip can have inactive lanes.
    unsigned at = ops::kBallotLanes;
#pragma unroll 1
    for (; at + ops::kBallotLanes < pieces; at += 2 * ops::kBallotLanes) {
      const Piece middle = walk.advance(piece);
      const Trip other = load(*current.slot, at + lane, middle.row, high);
      store(args, run, piece, held, high);
      piece = walk.advance(middle);
      const unsigned index = at + ops::kBallotLanes + lane;
      const bool live = index < pieces;
      held = load(*current.slot, live ? index : 0, live ? piece.row : 0, high);
      store(args, run, middle, other, high);
    }
    if (at < pieces) {
      const Piece next = walk.advance(piece);
      const bool live = at + lane < pieces;
      const Trip ahead = load(*current.slot, live ? at + lane : 0, live ? next.row : 0, high);
      store(args, run, piece, held, high);
      held = ahead;
      piece = next;
    }

    //: Overlap the next run's first trip only when every lane has acquired its slot.
    const bool wrap = slot + 1 == S::kDepth;
    const unsigned next = wrap ? 0 : slot + 1;
    const unsigned phase = parity ^ wrap;
    const Stage following = ring.at(next);
    const bool landed = ops::mbar_test(following.ready, phase, i + kWarps < end);
    prefetched = ops::lane_all(landed);
    const Trip last = held;
    if (prefetched) held = load(*following.slot, lane, start.row, high);
    store(args, run, piece, last, high);
    //: Order every lane's last shared read before the elected lane refills the slot.
    const unsigned refill = i + kWarps * S::kDepth;
    if (refill < end) {
      ops::async_fence();
      ops::warp_sync();
      current.issue(args, walk.run(refill), lead);
    }
    slot = next;
    parity = phase;
  }
}

template <int Stamp>
cudaError_t launch(const float* num, const float* den, __nv_bfloat16* y, float eps, unsigned batch,
                   unsigned tokens, unsigned heads, unsigned channels, unsigned sms,
                   Destination destination, cudaStream_t stream) {
  using S = Storage<arch::BuildTag<arch::Build{arch::kArch}>>;
  constexpr auto kernel = readout_kernel<arch::kArch, Stamp>;
  constexpr int bytes = static_cast<int>(S::Tiles::kBytes);
  const auto status =
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (status != cudaSuccess) return status;
  const Arguments args{num, den, y, eps,
                       Walk::open(batch, tokens, heads, channels, sms, destination)};
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(args.walk.blocks.size);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  return stamp_rows::launch_kernel<Stamp>(config, kernel, "readout_kernel", args);
}

}  // namespace fsla::readout::blackwell

#define FSLA_READOUT_ARM_DEFINE(Index, Stamp)                                           \
  template cudaError_t fsla::readout::blackwell::launch<Stamp>(                         \
      const float*, const float*, __nv_bfloat16*, float, unsigned, unsigned, unsigned, \
      unsigned, unsigned, fsla::readout::blackwell::Destination, cudaStream_t);
