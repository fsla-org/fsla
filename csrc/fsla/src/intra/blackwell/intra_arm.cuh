// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The Blackwell intra CTA: two read blocks of a window (docs/specs/kernels/intra/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/copy.cuh"
#include "common/atoms/tensor.cuh"
#include "common/select.cuh"
#include "intra/blackwell/drain.cuh"
#include "intra/blackwell/issue.cuh"
#include "intra/blackwell/launch.cuh"
#include "intra/blackwell/scale.cuh"
#include "intra/blackwell/storage.cuh"
#include "intra/blackwell/supply.cuh"
#include "intra/blackwell/widen.cuh"
#include "plan/prefill_arms.h"

namespace fsla::intra::blackwell {

//: FIXED by the BF16 encoding of one, a pair a word
inline constexpr std::uint32_t kOnes = 0x3F803F80u;

template <int kCc, int Channels, int Depth, int Widest, int Window, int Stamp>
__global__ __launch_bounds__(kThreads, 1) void intra_kernel(
    const __grid_constant__ Arguments args) {
  using Bt = arch::BuildTag<arch::Build{kCc}>;
  using S = Storage<Bt, Channels, Widest, Depth>;
  using Tiles = typename S::Tiles;
  static_assert(Window % (2 * Layout::kReadBlock) == 0);
  static_assert(Depth >= 1 && Depth <= Layout::kMaxLevels && Widest >= Layout::kBlockDigits
                && Widest <= Layout::kMaxWidth);
  static_assert(Channels % plan::kIntraWidths[0] == 0 && Channels >= plan::kIntraWidths[0]
                && Channels <= plan::kIntraWidths[3]);
  static_assert(Layout::kSliceBytes == kThreads * S::kLineBytes);

  //: @region entry
  const int thread = static_cast<int>(threadIdx.x);
  const int warp = ops::warp_uniform(thread / ops::kBallotLanes);
  const int lane = thread % ops::kBallotLanes;
  const bool first = lane == 0;
  const int place = blockIdx.x, head = blockIdx.y, batch = blockIdx.z;
  auto& edges = *Tiles::template get<Controls>();
  if (warp == kIssuer) ops::reserve_tensor<Layout::kColumns>(ops::smem_addr(&edges.tensor_base));
  init_handoffs(edges, thread, args.fit.pair_stages);
  const unsigned line = thread * S::kLineBytes;
  if (thread < Layout::kWriteTile) ops::store_shared_vec16(S::zeros() + line, uint4{});
#pragma unroll 1
  for (int stage = 0; stage < args.fit.depth; ++stage)
    ops::store_shared_vec16(S::values(stage) + S::kLayout.ones() + line,
                            uint4{kOnes, kOnes, kOnes, kOnes});
  ops::async_fence();
  ops::rendezvous();

  const auto base =
      static_cast<std::uint32_t>(ops::warp_uniform(static_cast<int>(edges.tensor_base)));
  if (warp < kScaleWarps) {
    //: @region scale
    take_registers<kScaleRegisters>();
    //: each warpgroup forms its walk at its own register count: one formed at entry has no home in the least of them
    const Walk walk = Walk::open<Window>(args.tokens, place, head, batch).uniform();
    Scale<S, Channels, Depth, Widest>{
        edges, args, walk, warp % kLaneQuarters, warp / kLaneQuarters, lane, first, base}
        .run();
  } else if (warp < kIssuer) {
    //: @region drain
    take_registers<kDrainRegisters<Channels>>();
    const Walk walk = Walk::open<Window>(args.tokens, place, head, batch).uniform();
    const int row = warp % kLaneQuarters * ops::kBallotLanes + lane;
    Drain<S, Channels, Depth, Widest>{edges, args, walk, static_cast<unsigned>(row), first, base}
        .run();
  } else {
    take_registers<kIssueRegisters<Channels>>();
    const Walk walk = Walk::open<Window>(args.tokens, place, head, batch).uniform();
    if (warp == kIssuer) {
      //: @region issue
      Issue<S, Channels, Depth, Widest>{edges, args, ops::elect_issuer(), base}.run(walk);
    } else if (warp == kIssuer + 1) {
      //: @region supply
      Supply<S, Depth, Widest>{edges, args, walk, ops::elect_issuer()}.write();
    } else if (warp == kIssuer + kSupplyLanes) {
      Supply<S, Depth, Widest>{edges, args, walk, ops::elect_issuer()}.values();
    } else if constexpr (Widest == Layout::kBlockDigits) {
      //: @region widen
      Widen<S, Depth>{edges, args, walk, lane, first}.run();
    }
  }

  //: @region exit
  ops::rendezvous();
  if (warp == kIssuer) ops::release_tensor<Layout::kColumns>(edges.tensor_base);
}

template <int Channels, int Depth, int Widest, int Window, int Stamp>
cudaError_t launch(const Arguments& args, std::int64_t batch, bool dependent, cudaStream_t stream) {
  using Bt = arch::BuildTag<arch::Build{arch::kArch}>;
  using S = Storage<Bt, Channels, Widest, Depth>;
  using Tiles = typename S::Tiles;

  Arguments call = args;
  call.fit = S::kLayout.fit(args.widths, args.levels, args.read_terms, {S::kRingBytes});
  //: a write stage holds a pair of levels with one term in hand, and all the levels with several
  const bool alone = call.fit.in_hand == 1;
  unsigned before = 0, bytes = 0;
  //: a widened digit is short of its own by a power of two on each side of a level's score
  if constexpr (Widest == Layout::kBlockDigits)
    call.unit *= static_cast<float>(std::uint64_t{1} << 2 * ops::kByteScaleBits * Depth);
  for (int l = 0; l < args.levels; ++l) {
    const bool opens = alone ? l % 2 == 0 : l == 0;
    const unsigned steps = static_cast<unsigned>(level_steps(args.widths[l]));
    if (opens) bytes = 0;
    call.level[l] = {steps, before, bytes / S::kLineBytes, args.widths[l] <= Layout::kBlockDigits};
    before += steps;
    bytes += Layout::widened(Widest) * static_cast<unsigned>(args.widths[l]) * Layout::kWriteTile;
  }
  const int stay = call.fit.in_hand * call.fit.term_slices - call.fit.swapped;
  call.swapped = {stay / call.fit.term_slices, 0, stay % call.fit.term_slices};
  while (call.swapped.step >= static_cast<int>(call.level[call.swapped.level].steps))
    call.swapped.step -= static_cast<int>(call.level[call.swapped.level++].steps);

  constexpr auto kernel = intra_kernel<arch::kArch, Channels, Depth, Widest, Window, Stamp>;
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(Tiles::kBytes));
  if (status != cudaSuccess) return status;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = dependent;

  cudaLaunchConfig_t config{};
  //: a CTA a pair of read blocks of a window, of a write head, of a batch
  config.gridDim = dim3(Window / (2 * Layout::kReadBlock) * (1 + (args.tokens - 1) / Window),
                        args.heads, static_cast<unsigned>(batch));
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = Tiles::kBytes;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, call);
}

}  // namespace fsla::intra::blackwell

#define FSLA_INTRA_ARM_DEFINE(Index, Channels, Depth, Widest, Window, Stamp)                   \
  template cudaError_t fsla::intra::blackwell::launch<Channels, Depth, Widest, Window, Stamp>( \
      const fsla::intra::blackwell::Arguments&, std::int64_t, bool, cudaStream_t);
