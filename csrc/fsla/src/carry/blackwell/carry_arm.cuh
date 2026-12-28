// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The resident Blackwell carry CTA (docs/specs/kernels/carry/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/worker.cuh"
#include "carry/blackwell/state.cuh"
#include "common/stamp_rows.cuh"
#include "common/atoms/registers.cuh"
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
  using Shape = plan::CarryShapeLayout<Share>;
  ops::dependents_launch();
  if (!warp) ops::reserve_tensor<FoldTiles::kColumns>(ops::smem_addr(&arena.tensor));
  arena.ring.initialize(thread);
  if (thread < Layout::kTeams) arena.stage[thread].initialize();

  ops::dependency_wait();
  ops::rendezvous();
  const auto log = [](unsigned n) { return unsigned(ops::last_set(n)); };
  if (warp == 0 && !lane) arena.traversal[0] = MaskBox::at<Levels, false>(args, blockIdx.x, log);
  if (warp == 1 && !lane) arena.traversal[1] = MaskBox::at<Levels, true>(args, blockIdx.x, log);
  if (warp == 2 && !lane) arena.mapping = StateMap::of<Levels>(*args.record, log);
  if (warp == 3 && !lane) arena.route = args.record->route;
  if (!thread) {
    const unsigned group = windows > fresh ? args.record->group : 1u;
    arena.publication.initialize(group, blockIdx.x & (args.cluster - group), Shape::kImageBytes);
  }
  ops::mbar_init_fence();
  if (warp >= Layout::kSchedulers) {
    const unsigned worker = warp - Layout::kSchedulers;
    static_for<Layout::kContexts>([&](auto i) {
      FoldTiles::clear(arena.tensor, worker / Layout::kStreamWarps + Layout::kTeams * i,
                       worker % Layout::kStreamWarps);
    });
  }
  ops::rendezvous();
  if (args.cluster > 1) ops::cluster_rendezvous();
  const auto& route = arena.route;
  const unsigned fragment = log(route.fragment);
  const FoldGeometry geometry{route.volume >> fragment, log(route.fold) - fragment, route.banks};
  //: A selector is a 16 by 8 BF16 matrix. Two rows of 256 threads cover all four.
  if (thread < 256) {
    const unsigned k = (thread / 8) % 16;
    auto* selectors = reinterpret_cast<unsigned short*>(Tiles::template get<CarryPrefix>());
    static_for<2>([&](auto i) {
      const unsigned at = thread + i * 256;
      const unsigned col = 2 * (at / 128) + (((k >> 1) ^ (k >> 3)) & 1);
      selectors[FoldTiles::kSelectors / 2 + at] = (at % 8 == col) ? 0x3f80 : 0;
    });
  }
  ops::async_fence();
  if (thread < 4) arena.packets[thread] = FoldPackets::of(geometry, thread);
  if (thread == 2 * ops::kBallotLanes) {
    const unsigned writer = arena.traversal[0].writer;
    const auto& in = args.writers;
    const auto batch = __umulhi(writer, in.reciprocal);
    const auto rem = writer - batch * in.heads;
    const auto head = rem >= in.heads ? rem - in.heads : rem;
    arena.value_origin = (batch + (rem >= in.heads)) * args.tokens * in.heads + head;
  }
  if (thread == 0)
    DigitProjection<Levels, 16>::prepare(arena.layouts[0], arena.traversal[0], route.span());
  if (thread == 1 && route.banks == 2)
    DigitProjection<Levels, 8>::prepare(arena.paired_fold, arena.traversal[0], route.fragment);
  if (thread == ops::kBallotLanes)
    DigitProjection<Levels, Shape::kReadWarp>::prepare(arena.layouts[1], arena.traversal[1],
                                                       route.band);
  if (thread < geometry.destinations()) {
    uint4 digits{};
    const auto span = route.span();
    const auto offset = [&](unsigned q) {
      const auto bank = q & (geometry.banks - 1);
      const auto frag = geometry.banks * thread + bank;
      const auto pos = (q >> log(geometry.banks)) * span;
      return frag < geometry.fragments && pos < route.fragment
                 ? DigitProjection<Levels, 16>::origin(
                       arena.traversal[0], frag * route.fragment + pos, frag >> geometry.fan_bits)
                 : 0u;
    };
    digits = {offset(0), offset(1), offset(2), offset(3)};
    arena.fold_origins[thread] = digits;
  }
  if (thread < (route.volume >> log(route.band))) {
    const unsigned y = thread * route.band;
    arena.bands[thread] = read_entry<Levels>(arena.traversal[1], y >> log(route.read),
                                             y & (route.read - 1), route.band);
  }
  const unsigned segment = min(route.read, Shape::kSegment);
  if (thread < (route.volume >> log(segment)))
    arena.descriptors[thread] =
        ReadImage<Share>::seed(thread, segment)
        + ops::MatrixDescriptor::local_line(ops::smem_addr(&arena) + Layout::kPrefixBytes);
  if (warp >= Layout::kSchedulers && windows > fresh) {
    const auto map = arena.mapping;
    const unsigned local = blockIdx.x & (arena.publication.group - 1);
    const unsigned x = thread - Layout::kSchedulers * ops::kBallotLanes;
    const unsigned bits = log(min(arena.route.read, Shape::kSegment));
    constexpr unsigned rows = Layout::kWorkers * ops::kBallotLanes;
    static_for<Shape::kVolume / rows>([&](auto j) {
      ReadImage<Share>::template bind<Levels>(arena, map, local, x + j * rows, bits);
    });
  }
  ops::rendezvous();
  ops::after_tensor_handoff();
  if (warp < Layout::kSchedulers) {
    ops::registers_down<Layout::kProducerRegisters>();
    Scheduler scheduler{arena, {arena.ring, warp, lane}};
#pragma unroll 1
    for (unsigned phase = fresh; phase < 2 * windows; ++phase)
      scheduler.phase<Levels>(args, geometry, phase);
  } else {
    const unsigned worker = warp - Layout::kSchedulers;
    ops::registers_up<Layout::kWorkerRegisters>();
    Worker<Levels, Share> service{arena,
                                  worker / Layout::kStreamWarps,
                                  worker % Layout::kStreamWarps,
                                  lane,
                                  blockIdx.y,
                                  args,
                                  ops::elect_issuer()};
    const auto state = [&](auto input) {
      auto plane = StatePlane::of<Levels>(args, arena.traversal[0]);
#pragma unroll 1
      for (unsigned i = 0; i < Layout::kContexts; ++i) {
        const StateOwner<Share> owner{service.stream(i), service.rank, lane, blockIdx.y};
        plane.template transfer<decltype(input)::value, Levels>(args, owner, arena.mapping, arena);
      }
    };
    if (args.entry) {
      state(std::true_type{});
      ops::rendezvous_group(9 + service.team, 128);
      ops::after_tensor_handoff();
    }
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
