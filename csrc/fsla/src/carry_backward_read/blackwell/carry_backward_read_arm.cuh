// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The ascending scan and the geometry of its dependent launch.
#pragma once

#include <cuda_runtime.h>

#include "carry_backward_read/blackwell/launch.cuh"
#include "carry_backward_read/blackwell/worker.cuh"
#include "carry/blackwell/state.cuh"
#include "common/stamp_rows.cuh"
#include "common/select.cuh"
#include "common/smem_layout.cuh"
#include "plan/carry_layout.h"

namespace fsla::carry_backward_read::blackwell {

using carry::blackwell::Scheduler;
using carry::MaskBox;
using carry::StateMap;
using carry::PageCursor;
using carry::PhaseStream;
using carry::DigitProjection;

inline constexpr int kThreads = Layout::kWarps * ops::kBallotLanes;
struct OperandStages;

template <class Bt, unsigned Share>
using CarryTiles =
    SmemLayout<Bt, 1, Reserved<CarryPrefix, uint4, EntryImage<Share>::kFixed / sizeof(uint4)>,
               Reserved<WorkerScratch, WorkerScratch, Layout::kSchedulers>,
               Rest<OperandStages, uint4>>;

template <int kCc, int Levels, int Share, int Window>
__global__ __launch_bounds__(kThreads, 1) void carry_backward_read_kernel(
    const __grid_constant__ Inputs args) {
  //: @region entry
  using Tiles = CarryTiles<arch::BuildTag<arch::Build{kCc}>, Share>;
  static_assert(Tiles::kBytes >= Layout::kRequiredBytes);
  static_assert(Window == Layout::kMaskWords * ops::kBallotLanes);
  auto& arena = *reinterpret_cast<CarryPrefix*>(Tiles::template get<CarryPrefix>());
  const unsigned thread = threadIdx.x;
  const unsigned warp = ops::warp_uniform(thread / ops::kBallotLanes);
  const unsigned lane = thread % ops::kBallotLanes;
  const unsigned windows = (args.tokens + Window - 1) / Window;
  const unsigned fresh = !args.entry;
  const carry::ScanClock clock{windows, args.entry != nullptr};
  using Shape = plan::CarryShapeLayout<Share>;
  ops::dependents_launch();
  if (!warp) ops::reserve_tensor<FoldTiles::kColumns>(ops::smem_addr(&arena.tensor));
  static_assert(Tiles::template offset<WorkerScratch>() == EntryImage<Share>::kFixed);
  static_assert(Tiles::template offset<OperandStages>()
                == EntryImage<Share>::kFixed + Layout::kScratchBytes * Layout::kSchedulers);
  auto* scratch = Tiles::template get<WorkerScratch>();
  arena.ring.initialize(scratch, thread);
  if (thread < Layout::kSchedulers) arena.stage[thread].initialize();
  if constexpr (Shape::kPartialSlots < Layout::kSchedulers) {
    if (thread < kTurnPairs) arena.turns[thread].initialize();
  }

  ops::dependency_wait();
  ops::rendezvous();
  const auto log = [](unsigned n) { return unsigned(ops::last_set(n)); };
  const auto& plan_record = args.records[blockIdx.x >> args.box_bits];
  const auto& record = plan_record.geometry;
  if (warp == 0 && !lane)
    arena.traversal[0] = MaskBox::at<Levels, false>(args, record, blockIdx.x, log);
  if (warp == 1 && !lane)
    arena.traversal[1] = MaskBox::at<Levels, true>(args, record, blockIdx.x, log);
  if (warp == 2 && !lane) arena.mapping = StateMap::of<Levels>(record, log);
  if (warp == 3 && !lane) {
    arena.route = record.route;
    arena.scan = plan_record.scan;
  }
  if (!thread) {
    const unsigned group = windows > fresh ? record.group : 1u;
    arena.publication.initialize(group, blockIdx.x & (args.cluster - group),
                                 EntryImage<Share>::kBytes, record.route.workers);
  }
  ops::mbar_init_fence();
  if (warp >= Layout::kSchedulers) {
    const unsigned worker = warp - Layout::kSchedulers;
    FoldTiles::clear(arena.tensor, worker / Layout::kStreamWarps, worker % Layout::kStreamWarps);
  }
  ops::rendezvous();
  if (args.cluster > 1) ops::cluster_rendezvous();
  const auto& route = arena.route;
  const unsigned fragment = log(route.fragment);
  const FoldGeometry geometry{route.volume >> fragment, log(route.fold) - fragment, route.banks};
  if (thread < 4 * 16 * 8) {
    const unsigned k = (thread / 8) % 16;
    const unsigned col = 2 * (thread / 128) + (((k >> 1) ^ (k >> 3)) & 1);
    auto* selectors = reinterpret_cast<unsigned short*>(Tiles::template get<CarryPrefix>());
    selectors[EntryImage<Share>::kControl / 2 + thread] = (thread % 8 == col) ? 0x3f80 : 0;
  }
  ops::async_fence();
  if (thread < Layout::kWorkers) {
    const unsigned team = thread / Layout::kStreamWarps;
    const unsigned rank = thread % Layout::kStreamWarps;
    Worker<Levels, Share>::prepare(arena, scratch[team], geometry, team, rank);
  }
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
                                                       Layout::kPacket);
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
    const unsigned rect = thread & (arena.scan.rectangles - 1);
    const unsigned list = thread >> log(arena.scan.rectangles);
    const carry::Rectangle order{arena.scan.leading_lines, arena.scan.height};
    arena.bands[thread].x =
        DigitProjection<Levels, 16>::origin(arena.traversal[1], order.origin(rect), list);
  }
  if (warp >= Layout::kSchedulers && windows > fresh) {
    const unsigned local = blockIdx.x & (arena.publication.group - 1);
    const unsigned x = thread - Layout::kSchedulers * ops::kBallotLanes;
    constexpr unsigned rows = Layout::kWorkers * ops::kBallotLanes;
    static_for<Shape::kVolume / rows>([&](auto j) {
      const auto leaf = x + j * rows;
      if (leaf < route.volume) EntryImage<Share>::template bind<Levels>(arena, local, leaf);
    });
  }
  ops::rendezvous();
  ops::after_tensor_handoff();
  const auto page = [&](unsigned team) {
    auto port = PageCursor::bind(ops::smem_addr(&arena.ring.first[team]),
                                 ops::smem_addr(&scratch[team].next));
    port.flip = ops::taken_here(port.flip);
    return port;
  };
  if (warp < Layout::kSchedulers) {
    Scheduler scheduler{arena, {page(warp), warp, lane}};
    const auto workers = ops::warp_uniform(route.workers);
    const auto stream = PhaseStream::of(warp, workers, fresh);
#pragma unroll 1
    for (unsigned phase = stream.first; phase < 2 * windows; phase = stream.next(phase, fresh))
      if (clock.active(phase))
        scheduler.phase<Levels>(args, geometry, phase, stream.local, workers);
  } else {
    const unsigned worker = warp - Layout::kSchedulers;
    Worker<Levels, Share> service{arena,
                                  scratch[worker / Layout::kStreamWarps],
                                  worker / Layout::kStreamWarps,
                                  worker % Layout::kStreamWarps,
                                  blockIdx.y,
                                  args,
                                  ops::elect_issuer(),
                                  page(worker / Layout::kStreamWarps)};
    service.run(clock);
  }
  //: @region exit
  ops::before_tensor_handoff();
  ops::rendezvous();
  ops::after_tensor_handoff();
  if (args.cluster > 1) ops::cluster_rendezvous();
  if (!warp) ops::release_tensor<FoldTiles::kColumns>(arena.tensor);
}

//: Use the same launch shape for occupancy and execution.
template <int Share>
struct ClusterLaunch {
  cudaLaunchAttribute attributes[2]{};
  cudaLaunchConfig_t config{};

  ClusterLaunch(unsigned boxes, unsigned slices, unsigned cluster) {
    config.gridDim = dim3(boxes, slices);
    config.blockDim = dim3(kThreads);
    config.dynamicSmemBytes = CarryTiles<arch::BuildTag<arch::Build{arch::kArch}>, Share>::kBytes;
    config.attrs = attributes;
    if (cluster > 1) {
      auto& dim = attributes[config.numAttrs++];
      dim.id = cudaLaunchAttributeClusterDimension;
      dim.val.clusterDim = {cluster, 1, 1};
    }
  }
};

template <int Depth, int Share, int Window>
cudaError_t capacity(unsigned boxes, unsigned slices, unsigned cluster, int* resident) {
  constexpr auto kernel = carry_backward_read_kernel<arch::kArch, Depth, Share, Window>;
  ClusterLaunch<Share> launch(boxes, slices, cluster);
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

template <int Depth, int Share, int Window>
cudaError_t launch(const Inputs& args, unsigned boxes, unsigned slices, cudaStream_t stream) {
  constexpr auto kernel = carry_backward_read_kernel<arch::kArch, Depth, Share, Window>;
  ClusterLaunch<Share> launch(boxes, slices, args.cluster);
  auto& config = launch.config;
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           config.dynamicSmemBytes);
  if (status != cudaSuccess) return status;
  auto& attribute = launch.attributes[config.numAttrs++];
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.stream = stream;
  return stamp_rows::launch_kernel<0>(config, kernel, "carry_backward_read_kernel", args);
}

}  // namespace fsla::carry_backward_read::blackwell

#define FSLA_CARRY_BACKWARD_READ_ARM_DEFINE(Index, Depth, Share, Window) \
  template cudaError_t fsla::carry_backward_read::blackwell::capacity<Depth,Share,Window>(unsigned,unsigned,unsigned,int*); \
  template cudaError_t fsla::carry_backward_read::blackwell::launch<Depth,Share,Window>( \
      const fsla::carry_backward_read::blackwell::Inputs&,unsigned,unsigned,cudaStream_t);
