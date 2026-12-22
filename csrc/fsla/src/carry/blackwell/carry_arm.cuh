// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The resident Blackwell carry CTA (docs/specs/kernels/carry/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/read.cuh"
#include "carry/blackwell/state.cuh"
#include "carry/blackwell/storage.cuh"
#include "carry/blackwell/stream.cuh"
#include "common/atoms/tensor.cuh"
#include "common/select.cuh"
#include "common/stamp_rows.cuh"

namespace fsla::carry::blackwell {

//: FIXED by the write schedulers, the read schedulers, the issuer and the tensor workers of the family spec.
inline constexpr int kWriters = plan::CarryLayout::kWriteSchedulers;
inline constexpr int kIssuer = kWriters + kListers;
inline constexpr int kThreads = (kIssuer + 1 + kWorkers) * ops::kBallotLanes;
//: FIXED by a warp reaching the tensor lanes of its own index modulo four.
static_assert((kIssuer + 1) % kGroupWarps == 0);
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
  auto* groups = Tiles::template get<ReadSlots>();
  if (warp == kIssuer) ops::reserve_tensor<kColumns>(ops::smem_addr(&edges.tensor_base));
  auto& stream = Tiles::template get<Controls>()->stream;
  init_handoffs(edges, slots, groups, thread);
  init_stream(stream, thread);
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
  static_assert(Window % plan::CarryLayout::kPage == 0);
  const int windows = 1 + (args.tokens - 1) / Window;
  //: The image's barriers count the cluster's CTAs, which the plan gives. No CTA stores into a
  //: peer or arrives on it before every CTA of the cluster has them.
  const int members = static_cast<int>(Box<Levels>::members(*args.record));
  if (thread == 0) init_image_handoffs(edges, members);
  ops::rendezvous();
  ops::cluster_rendezvous();
  if constexpr (Stamp > 0) stamps.stamp(warpline::id(warpline::kPhaseBegin, 1));

  //: The scheduler's warps: a lister, the copiers about a spare, a lister. The read side is empty
  //: until its stage.
  constexpr int kLastLister = kIssuer - 1;
  //: The spare shares the issuer's sub-partition, a warp's being its index modulo the four.
  constexpr int kSpare = kIssuer - kGroupWarps;
  static_assert(kLastLister - 2 == kCopiers);
  if (warp == 0 || warp == kLastLister) {
    //: @region supply
    FoldLister<Bt, Levels, Share, Window>::produce(args, blockIdx.x, stream, windows, lane,
                                                   warp == 0 ? 0u : 1u);
  } else if (warp < kLastLister && warp != kSpare) {
    FoldCopier<Bt, Levels, Share, Window>::run(args, blockIdx.x, stream, windows, lane,
                                               warp - 1 - (warp > kSpare));
  } else if (warp == kIssuer) {
    auto issuer = FoldIssuer<Bt, Levels, Share>::open(args, blockIdx.x, stream, edges.tensor_base);
    const bool elected = ops::elect_issuer();
    //: A burst waits for its own expanders alone, and the two members of a rank load alternate
    //: slabs: the first step waits for all of them.
#pragma unroll 1
    for (int member = 0; member < kGroups / kGroupWarps; ++member)
      ops::mbar_wait_suspended(ops::smem_addr(&edges.captured[member]), 0);
    issuer.run(windows, lane, elected);
    ops::commit_tensor(ops::smem_addr(&edges.done), elected);
  } else if (warp > kIssuer) {
    const auto rank = warp & (kGroupWarps - 1);
    const unsigned member = (warp - kIssuer - 1) / kGroupWarps;
    using Captor = State<Bt, Levels, Share>;
    const auto state = Captor::open(args, blockIdx.x, edges.tensor_base, rank, lane);
    using Producer = Expand<Bt, Levels, Share>;
    const bool lead = ops::lane_all(member == 0);
    if (lead) Producer::open(args, state.box, rank, member, lane, edges.tensor_base).initialize();
    state.enter(member);
    ops::mbar_arrive_if(ops::smem_addr(&edges.captured[member]), lane == 0);
    auto expander = FoldExpander<Bt, Levels, Share>::open(args, state.box, stream, rank, member,
                                                          lane, edges.tensor_base);
    expander.run(windows);
    if (lead) {
      ops::mbar_wait_suspended(ops::smem_addr(&edges.done), 0);
      state.exit();
    }
  }

  //: No CTA leaves while a peer may still store into it or arrive on it.
  //: @region exit
  ops::rendezvous();
  ops::cluster_rendezvous();
  if (warp == kIssuer) ops::release_tensor<kColumns>(edges.tensor_base);
  if constexpr (Stamp > 0) {
    stamps.mark(warpline::id(warpline::kLaunchEnd, 0));
    stamps.close();
  }
}

template <int Depth, int Share, int Window, int Stamp>
cudaError_t launch(const Arguments& args, std::int64_t blocks, int cluster, cudaStream_t stream) {
  using Bt = arch::BuildTag<arch::Build{arch::kArch}>;
  using Tiles = typename Storage<Bt, Depth, Share>::Tiles;
  constexpr auto kernel = carry_kernel<arch::kArch, Depth, Share, Window, Stamp>;
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(Tiles::kBytes));
  if (status != cudaSuccess) return status;
  //: Consecutive blocks are one cluster: a block's rank in it is its low bits (`Box::at`).
  cudaLaunchAttribute attributes[2]{};
  attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attributes[0].val.programmaticStreamSerializationAllowed = 1;
  attributes[1].id = cudaLaunchAttributeClusterDimension;
  attributes[1].val.clusterDim.x = static_cast<unsigned>(cluster);
  attributes[1].val.clusterDim.y = 1;
  attributes[1].val.clusterDim.z = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(blocks));
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = Tiles::kBytes;
  config.stream = stream;
  config.attrs = attributes;
  config.numAttrs = 2;
  if constexpr (Stamp > 0) {
    if (!stamp_rows::bind(stream, "carry_kernel", config.gridDim, kThreads, kStampCap))
      return cudaSuccess;
  }
  return cudaLaunchKernelEx(&config, kernel, args);
}

template <int Depth, int Share, int Window, int Stamp>
int resident_clusters(int cluster) {
  using Bt = arch::BuildTag<arch::Build{arch::kArch}>;
  using Tiles = typename Storage<Bt, Depth, Share>::Tiles;
  constexpr auto kernel = carry_kernel<arch::kArch, Depth, Share, Window, Stamp>;
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(Tiles::kBytes))
      != cudaSuccess)
    return 0;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim.x = static_cast<unsigned>(cluster);
  attribute.val.clusterDim.y = 1;
  attribute.val.clusterDim.z = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(cluster));
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = Tiles::kBytes;
  config.attrs = &attribute;
  config.numAttrs = 1;
  int count = 0;
  return cudaOccupancyMaxActiveClusters(&count, kernel, &config) == cudaSuccess ? count : 0;
}

}  // namespace fsla::carry::blackwell

#define FSLA_CARRY_ARM_DEFINE(Index, Depth, Share, Window, Stamp)                     \
  template cudaError_t fsla::carry::blackwell::launch<Depth, Share, Window, Stamp>(          \
      const fsla::carry::blackwell::Arguments&, std::int64_t, int, cudaStream_t);     \
  template int fsla::carry::blackwell::resident_clusters<Depth, Share, Window, Stamp>(int);
