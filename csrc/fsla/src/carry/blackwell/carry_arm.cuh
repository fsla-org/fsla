// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The resident Blackwell carry CTA (docs/specs/kernels/carry/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "carry/blackwell/drain.cuh"
#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/pipeline.cuh"
#include "carry/blackwell/storage.cuh"
#include "common/atoms/tensor.cuh"
#include "common/select.cuh"
#include "common/stamp_rows.cuh"

namespace fsla::carry::blackwell {

//: FIXED by the supply, fold, reader and drain groups in the family spec.
inline constexpr int kThreads = 4 * kGroupWarps * ops::kBallotLanes;
inline constexpr int kIssuer = kGroupWarps - 1;
inline constexpr int kStampCap = 2 * 2 + 2;

template <int kCc, int Levels, int Share, int Window, int Stamp>
__global__ __launch_bounds__(kThreads, 1) void carry_kernel(
    const __grid_constant__ Arguments args) {
  using Bt = arch::BuildTag<arch::Build{kCc}>;
  using S = Storage<Bt, Levels, Share>;
  using Tiles = typename S::Tiles;
  constexpr int kColumns = Tensor<Share>::kCapacity;

  //: @region entry
  ops::dependents_launch();
  warpline::Cursor<kStampCap> stamps;
  if constexpr (Stamp > 0) {
    stamps = stamp_rows::warp_cursor<kStampCap>(blockIdx, gridDim, blockDim, threadIdx);
    stamps.mark(warpline::id(warpline::kLaunchBegin, 0));
    stamps.stamp(warpline::id(warpline::kPhaseBegin, 0));
  }
  const int thread = static_cast<int>(threadIdx.x);
  const int warp = ops::warp_uniform(thread / ops::kBallotLanes);
  const int lane = thread % ops::kBallotLanes;
  auto& edges = Tiles::template get<Controls>()->edges;
  auto* slots = Tiles::template get<Headers>();
  if (warp == kIssuer) ops::reserve_tensor<kColumns>(ops::smem_addr(&edges.tensor_base));
  init_handoffs(edges, slots, thread);
  ops::async_fence();
  ops::dependency_wait();
  if (thread < S::kValueBytes / 4) {
    const auto ones = S::payload(S::ones(args.record->rings));
    ops::store_shared_u32(ones + 4 * thread, 0x3f803f80u);
    ops::async_fence();
  }
  const int writers = 1 + (args.record->rings.writer_units[1] != 0);
  if (thread < kReader * kFoldStages) {
    unsigned span = 1;
    static_for<Levels>([&](auto i) { span *= args.record->fold.extent[i]; });
    const int ranks = FoldRanks::split(span, writers) ? kGroupWarps / 2 : kGroupWarps;
    edges.fold[thread].init(ranks, 1);
    ops::async_fence();
  }
  const int windows = 1 + (args.tokens - 1) / Window;
  ops::rendezvous();
  if constexpr (Stamp > 0) stamps.stamp(warpline::id(warpline::kPhaseBegin, 1));

  const Pipeline pipeline{edges, slots, windows, writers, lane};
  if (warp < kGroupWarps) {
    if (warp == kIssuer) {
      if (ops::elect_issuer())
        pipeline.issue(Issue<Bt, Levels, Share>::open(args, edges.tensor_base));
    } else {
      //: @region supply
      if (warp >= kReader) {
        Supply<Bt, Levels, Share, Window, true>::produce(args, blockIdx.x, slots, warp, windows,
                                                         writers, lane);
      } else if (ops::lane_all(warp < writers)) {
        Supply<Bt, Levels, Share, Window, false>::produce(args, blockIdx.x, slots, warp, windows,
                                                          writers, lane);
      }
    }
  } else if (warp < 2 * kGroupWarps) {
    using Publisher = State<Bt, Levels, Share>;
    const auto state =
        Publisher::open(args, blockIdx.x, edges.tensor_base, warp - kGroupWarps, lane);
    using Producer = Expand<Bt, Levels, Share, false>;
    pipeline.fold(state,
                  Producer::open(args, state.box, warp - kGroupWarps, lane, edges.tensor_base));
  } else if (warp < 3 * kGroupWarps) {
    const auto box = Box<Levels>::at(args.grid, *args.record, blockIdx.x);
    using Producer = Expand<Bt, Levels, Share, true>;
    pipeline.read(Producer::open(args, box, warp - 2 * kGroupWarps, lane, edges.tensor_base));
  } else {
    using Consumer = Drain<Bt, Levels, Share, Window>;
    pipeline.drain(
        Consumer::open(args, blockIdx.x, edges.tensor_base, warp - 3 * kGroupWarps, lane));
  }

  //: @region exit
  ops::rendezvous();
  if (warp == kIssuer) ops::release_tensor<kColumns>(edges.tensor_base);
  if constexpr (Stamp > 0) {
    stamps.mark(warpline::id(warpline::kLaunchEnd, 0));
    stamps.close();
  }
}

template <int Depth, int Share, int Window, int Stamp>
cudaError_t launch(const Arguments& args, std::int64_t blocks, cudaStream_t stream) {
  using Bt = arch::BuildTag<arch::Build{arch::kArch}>;
  using Tiles = typename Storage<Bt, Depth, Share>::Tiles;
  constexpr auto kernel = carry_kernel<arch::kArch, Depth, Share, Window, Stamp>;
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(Tiles::kBytes));
  if (status != cudaSuccess) return status;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(blocks));
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = Tiles::kBytes;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = 1;
  if constexpr (Stamp > 0) {
    if (!stamp_rows::bind(stream, "carry_kernel", config.gridDim, kThreads, kStampCap))
      return cudaSuccess;
  }
  return cudaLaunchKernelEx(&config, kernel, args);
}

}  // namespace fsla::carry::blackwell

#define FSLA_CARRY_ARM_DEFINE(Index, Depth, Share, Window, Stamp)                     \
  template cudaError_t fsla::carry::blackwell::launch<Depth, Share, Window, Stamp>(          \
      const fsla::carry::blackwell::Arguments&, std::int64_t, cudaStream_t);
