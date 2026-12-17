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
#include "common/atoms/registers.cuh"
#include "common/atoms/tensor.cuh"
#include "common/select.cuh"
#include "common/stamp_rows.cuh"

namespace fsla::carry::blackwell {

//: FIXED by the mixed, fold and read groups in the family spec.
inline constexpr int kThreads = (2 * kGroupWarps + kReaders + 1) * ops::kBallotLanes;
//: FIXED by the first warp of the mixed group owning tensor issue.
inline constexpr int kIssuer = 3 * kGroupWarps;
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
  static_assert(S::kValueBytes <= kThreads * sizeof(std::uint64_t));
  if (thread < S::kValueBytes / 8) {
    const auto ones = S::payload(S::ones(args.record->rings));
    const unsigned line = thread >> 1;
    const bool mass = (thread & 1) == 0 && ((line ^ (line >> 3)) & (Share / 8 - 1)) == 0;
    ops::store_shared_u64(ones + 8 * thread, mass ? 0x3f80u : 0u, 0u);
    ops::async_fence();
  }
  const int writers = 1 + (args.record->rings.writer_units[1] != 0);
  const int windows = 1 + (args.tokens - 1) / Window;
  ops::rendezvous();
  if constexpr (Stamp > 0) stamps.stamp(warpline::id(warpline::kPhaseBegin, 1));

  const Pipeline pipeline{edges, slots, windows, writers, lane};
  if (warp >= 2 * kGroupWarps && warp < kIssuer) {
    ops::registers_down<112>();
    const auto rank = warp - 2 * kGroupWarps;
    using Publisher = State<Bt, Levels, Share>;
    const auto state = Publisher::open(args, blockIdx.x, edges.tensor_base, rank, lane);
    using Producer = Expand<Bt, Levels, Share>;
    pipeline.fold(state, Producer::open(args, state.box, rank, lane, edges.tensor_base), Window);
  } else if (warp >= kGroupWarps && warp < 2 * kGroupWarps) {
    //: @region supply
    ops::registers_down<80>();
    const unsigned stream = (warp - kGroupWarps) / 2;
    if (ops::lane_all(stream < writers))
      Supply<Bt, Levels, Share, Window>::produce(args, blockIdx.x, slots, stream, windows, writers,
                                                 lane, warp & 1);
  } else {
    ops::registers_up<160>();
    if (warp == kIssuer) {
      Issue<Bt, Levels, Share>::open(args, edges.tensor_base, lane)
          .run(edges, slots, windows, writers, ops::elect_issuer());
    } else {
      //: @region readout
      const unsigned worker = warp < kGroupWarps ? warp : warp - (2 * kGroupWarps + 1);
      Drain<Bt, Levels, Share, Window>::read(args, blockIdx.x, pipeline, worker);
    }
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
