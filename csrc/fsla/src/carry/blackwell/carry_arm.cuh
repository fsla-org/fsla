// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The resident Blackwell carry CTA (docs/specs/kernels/carry/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/worker.cuh"
#include "carry/blackwell/state.cuh"
#include "common/stamp_rows.cuh"
#include "common/select.cuh"
#include "common/smem_layout.cuh"
#include "plan/carry_layout.h"

namespace fsla::carry::blackwell {

inline constexpr int kThreads = Layout::kWarps * ops::kBallotLanes;
struct OperandStages;

template <class Bt>
using CarryTiles =
    SmemLayout<Bt, 1, Reserved<CarryPrefix, uint4, Layout::kPrefixBytes / sizeof(uint4)>,
               Rest<OperandStages, uint4>>;

template <int kCc, int Levels, int Share, int Window, int Stamp>
__global__ __launch_bounds__(kThreads, 1) void carry_kernel(
    const __grid_constant__ ScheduleInputs args) {
  //: @region entry
  using Tiles = CarryTiles<arch::BuildTag<arch::Build{kCc}>>;
  static_assert(Tiles::kBytes >= Layout::kRequiredBytes);
  static_assert(Window == Layout::kMaskWords * ops::kBallotLanes);
  auto& arena = *reinterpret_cast<CarryPrefix*>(Tiles::template get<CarryPrefix>());
  const unsigned thread = threadIdx.x;
  const unsigned warp = ops::warp_uniform(thread / ops::kBallotLanes);
  const unsigned lane = thread % ops::kBallotLanes;
  const unsigned windows = (args.tokens + Window - 1) / Window;
  const unsigned fresh = !args.entry;
  static_assert(Stamp == 0);
  static_assert(Share == Layout::kQuarter);
  ops::dependents_launch();
  if (!warp) ops::reserve_tensor<FoldTiles::kColumns>(ops::smem_addr(&arena.tensor));
  if (thread < 4 * 16 * 8) {
    const unsigned k = (thread / 8) % 16;
    const unsigned col = 2 * (thread / 128) + (((k >> 1) ^ (k >> 3)) & 1);
    auto* selectors = reinterpret_cast<unsigned short*>(Tiles::template get<CarryPrefix>());
    selectors[FoldTiles::kSelectors / 2 + thread] = (thread % 8 == col) ? 0x3f80 : 0;
  }
  ops::async_fence();
  arena.ring.initialize(thread);
  if (thread < Layout::kSchedulers) arena.stage[thread].initialize();

  ops::dependency_wait();
  ops::rendezvous();
  const auto log = [](unsigned n) { return unsigned(ops::last_set(n)); };
  if (warp == 0 && !lane) arena.traversal[0] = MaskBox::at<Levels, false>(args, blockIdx.x, log);
  if (warp == 1 && !lane) arena.traversal[1] = MaskBox::at<Levels, true>(args, blockIdx.x, log);
  if (warp == 2 && !lane) arena.mapping = StateMap::of<Levels>(*args.record, log);
  if (warp == 3 && !lane) arena.route = args.record->route;
  if (!thread) {
    const unsigned group = windows > fresh ? args.record->group : 1u;
    arena.publication.initialize(group, blockIdx.x & (args.cluster - group));
  }
  ops::mbar_init_fence();
  if (warp >= Layout::kSchedulers) {
    const unsigned worker = warp - Layout::kSchedulers;
    FoldTiles::clear(arena.tensor, worker / Layout::kStreamWarps, worker % Layout::kStreamWarps);
  }
  ops::rendezvous();
  if (args.cluster > 1) ops::cluster_rendezvous();
  if (warp >= Layout::kSchedulers && windows > fresh) {
    const auto map = arena.mapping;
    const unsigned local = blockIdx.x & (arena.publication.group - 1);
    const unsigned x = thread - Layout::kSchedulers * ops::kBallotLanes;
    const unsigned bits = log(min(arena.route.read, 256u));
    static_assert(Layout::kVolume == 2 * Layout::kWorkers * ops::kBallotLanes);
    ReadImage::bind<Levels>(arena, map, local, x, bits);
    ReadImage::bind<Levels>(arena, map, local, x + Layout::kVolume / 2, bits);
  }
  ops::rendezvous();
  ops::after_tensor_handoff();
  if (warp < Layout::kSchedulers) {
    const auto& route = arena.route;
    const auto fragment = log(route.fragment);
    const FoldGeometry geometry{route.volume >> fragment, log(route.fold) - fragment};
    Scheduler scheduler{arena, {arena.ring, warp, lane}};
#pragma unroll 1
    for (unsigned phase = fresh; phase < 2 * windows; ++phase)
      scheduler.phase<Levels>(args, geometry, phase);
  } else {
    const unsigned worker = warp - Layout::kSchedulers;
    const auto& route = arena.route;
    const unsigned fan_bits = ops::last_set(route.fold) - ops::last_set(route.fragment);
    Worker<Levels> service{arena,
                           worker / Layout::kStreamWarps,
                           worker % Layout::kStreamWarps,
                           lane,
                           fan_bits,
                           blockIdx.y,
                           args,
                           ops::elect_issuer()};
    const StateOwner owner{service.team, service.rank, lane, blockIdx.y};
    const auto state = [&](auto input) {
      auto plane = StatePlane::of<Levels>(args, arena.traversal[0]);
      plane.template transfer<decltype(input)::value, Levels>(args, owner, arena.mapping,
                                                              arena.tensor);
    };
    if (args.entry) state(std::true_type{});
    service.run(windows, fresh);
    if (args.exit) {
      ops::after_tensor_handoff();
      state(std::false_type{});
    }
  }
  //: @region exit
  ops::before_tensor_handoff();
  ops::rendezvous();
  ops::after_tensor_handoff();
  if (args.cluster > 1) ops::cluster_rendezvous();
  if (!warp) ops::release_tensor<FoldTiles::kColumns>(arena.tensor);
}

//: Use the same launch shape for occupancy and execution.
struct ClusterLaunch {
  cudaLaunchAttribute attributes[2]{};
  cudaLaunchConfig_t config{};

  ClusterLaunch(unsigned boxes, unsigned slices, unsigned cluster) {
    config.gridDim = dim3(boxes, slices);
    config.blockDim = dim3(kThreads);
    config.dynamicSmemBytes = CarryTiles<arch::BuildTag<arch::Build{arch::kArch}>>::kBytes;
    config.attrs = attributes;
    if (cluster > 1) {
      auto& dim = attributes[config.numAttrs++];
      dim.id = cudaLaunchAttributeClusterDimension;
      dim.val.clusterDim = {cluster, 1, 1};
    }
  }
};

template <int Depth, int Share, int Window, int Stamp>
cudaError_t capacity(unsigned boxes, unsigned slices, unsigned cluster, int* resident) {
  constexpr auto kernel = carry_kernel<arch::kArch, Depth, Share, Window, Stamp>;
  ClusterLaunch launch(boxes, slices, cluster);
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           launch.config.dynamicSmemBytes);
  if (status != cudaSuccess) return status;
  const auto occupancy = cudaOccupancyMaxActiveClusters(resident, kernel, &launch.config);
  if (occupancy != cudaErrorInvalidClusterSize) return occupancy;
  //: An unsupported candidate has no resident clusters. Consume only this
  //: query's size error and propagate any other pending runtime failure.
  *resident = 0;
  const auto pending = cudaGetLastError();
  return pending == cudaErrorInvalidClusterSize ? cudaSuccess : pending;
}

template <int Depth, int Share, int Window, int Stamp>
cudaError_t launch(const ScheduleInputs& args, unsigned boxes, unsigned slices, bool dependent,
                   cudaStream_t stream) {
  constexpr auto kernel = carry_kernel<arch::kArch, Depth, Share, Window, Stamp>;
  ClusterLaunch launch(boxes, slices, args.cluster);
  auto& config = launch.config;
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           config.dynamicSmemBytes);
  if (status != cudaSuccess) return status;
  auto& attribute = launch.attributes[config.numAttrs++];
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = dependent;
  config.stream = stream;
  return stamp_rows::launch_kernel<Stamp>(config, kernel, "carry_kernel", args);
}

}  // namespace fsla::carry::blackwell

#define FSLA_CARRY_ARM_DEFINE(Index, Depth, Share, Window, Stamp) \
  template cudaError_t fsla::carry::blackwell::capacity<Depth,Share,Window,Stamp>(unsigned,unsigned,unsigned,int*); \
  template cudaError_t fsla::carry::blackwell::launch<Depth, Share, Window, Stamp>( \
      const fsla::carry::blackwell::ScheduleInputs&,unsigned,unsigned,bool,cudaStream_t);
