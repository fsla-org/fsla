// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The resident Blackwell carry CTA (docs/specs/kernels/carry/blackwell.md).
#pragma once
#include "common/atoms/registers.cuh"

#include <cuda_runtime.h>

#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/worker.cuh"
#include "carry/blackwell/state.cuh"
#include "common/carry/cluster.cuh"
#include "common/stamp_rows.cuh"
#include "common/select.cuh"
#include "common/smem_layout.cuh"
#include "plan/carry_layout.h"

namespace fsla::carry::blackwell {

using Forward = plan::CarryBlock::Forward;
inline constexpr int kThreads = Forward::kWarps * ops::kBallotLanes;
struct OperandStages;

template <class Bt>
using CarryTiles =
    SmemLayout<Bt, 1, Reserved<CarryPrefix, uint4, Layout::kFixedBytes / sizeof(uint4)>,
               Reserved<WorkerScratch, WorkerScratch, Layout::kSchedulers>,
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
  static_assert(Tiles::template offset<WorkerScratch>() == Layout::kFixedBytes);
  static_assert(Tiles::template offset<OperandStages>() == Layout::kOperandBase);
  auto* scratch = Tiles::template get<WorkerScratch>();
  arena.ring.initialize(scratch, thread, Forward::kTeamWarps);
  if (thread < Layout::kSchedulers) arena.stage[thread].initialize();
  if (thread < Forward::kRoleWarps) {
    auto& e = service_edges(arena, thread / Layout::kStreamWarps, thread % Layout::kStreamWarps);
    static_for<6>([&](auto i) { e.raw[i].initialize(1, 1); });
    static_for<2>([&](auto i) { e.scale[i].initialize(1, 1); });
  }
  if (thread < Layout::kReadTeams * Layout::kStreamWarps)
    arena.readers[thread / Layout::kStreamWarps].initialize(thread % Layout::kStreamWarps);

  ops::dependency_wait();
  ops::rendezvous();
  const auto log = [](unsigned n) { return unsigned(ops::last_set(n)); };
  const auto& record = args.records[blockIdx.x >> args.box_bits];
  if (warp == 0 && !lane)
    arena.traversal[0] = MaskBox::at<Levels, false>(args, record, blockIdx.x, log);
  if (warp == 1 && !lane)
    arena.traversal[1] = MaskBox::at<Levels, true>(args, record, blockIdx.x, log);
  if (warp == 2 && !lane) arena.mapping = StateMap::of<Levels>(record, log);
  if (warp == 3 && !lane) arena.route = record.route;
  if (!thread) {
    const unsigned group = windows > fresh ? record.group : 1u;
    arena.publication.initialize(group, blockIdx.x & (args.cluster - group), Shape::kImageBytes,
                                 Layout::kSchedulers);
  }
  ops::mbar_init_fence();
  if (warp < Forward::kDigits && warp >= Layout::kSchedulers) {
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
    selectors[FoldTiles::kSelectors / 2 + thread] = (thread % 8 == col) ? 0x3f80 : 0;
  }
  ops::async_fence();
  if (thread < Forward::kRoleWarps) {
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
  if (warp < Forward::kDigits && warp >= Layout::kSchedulers && windows > fresh) {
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
  const auto page = [&](unsigned team) {
    auto port = PageCursor::bind(ops::smem_addr(&arena.ring.first[team]),
                                 ops::smem_addr(&scratch[team].next));
    port.flip = ops::taken_here(port.flip);
    return port;
  };
  const auto serve = [&](auto role) {
    constexpr auto R = decltype(role)::value;
    const unsigned physical = (warp - Layout::kSchedulers) / Layout::kStreamWarps;
    const unsigned team = physical % Layout::kReadTeams;
    Worker<Levels, Share> service{arena,  scratch[team], team, warp % Layout::kStreamWarps,
                                  lane,   blockIdx.y,    args, ops::elect_issuer(),
                                  scratch};
    const StateOwner<Share> owner{physical, service.rank, lane, blockIdx.y};
    const auto state = [&](auto input) {
      auto plane = StatePlane::of<Levels>(args, arena.traversal[0]);
      plane.template transfer<decltype(input)::value, Levels>(args, owner, arena.mapping, arena);
    };
    if (args.entry) {
      if constexpr (R != Role::kDigits) state(std::true_type{});
      service.join_workers();
      ops::after_tensor_handoff();
    }
    service.template run<R>(windows, fresh, physical);
    if constexpr (R != Role::kDigits) {
      if (args.exit) {
        ops::after_tensor_handoff();
        state(std::false_type{});
      }
    }
  };
  // The two value and two expansion groups also own state I/O. The
  // two digit groups only participate in its phase joins.
  if (warp >= Forward::kDigits) {
    ops::registers_down<Forward::kDigitGrant>();
    serve(std::integral_constant<Role, Role::kDigits>{});
  } else if (warp >= Forward::kValues && warp < Forward::kExpand) {
    ops::registers_down<Forward::kValueGrant>();
    serve(std::integral_constant<Role, Role::kValues>{});
  } else if (warp >= Forward::kExpand) {
    ops::registers_up<Forward::kComputeGrant>();
    serve(std::integral_constant<Role, Role::kExpand>{});
  } else {
    ops::registers_up<Forward::kComputeGrant>();
    Scheduler scheduler{arena, {page(warp), warp, lane}};
    const WindowPhases phases{warp, unsigned(ops::warp_uniform(route.workers)), fresh};
    const auto step = phases.folds() ? 1u : 2u;
#pragma unroll 1
    for (unsigned visit = step * fresh; visit < 2 * windows; visit += step) {
      const auto width = visit & 1 ? phases.folders : Layout::kSchedulers;
      scheduler.phase<Levels>(args, geometry, visit ^ 1, warp, width);
    }
  }
  //: @region exit
  ops::before_tensor_handoff();
  ops::rendezvous();
  ops::after_tensor_handoff();
  if (args.cluster > 1) ops::cluster_rendezvous();
  if (!warp) ops::release_tensor<FoldTiles::kColumns>(arena.tensor);
}

template <int Depth, int Share, int Window, int Stamp>
cudaError_t capacity(unsigned boxes, unsigned slices, unsigned cluster, int* resident) {
  constexpr auto kernel = carry_kernel<arch::kArch, Depth, Share, Window, Stamp>;
  ClusterLaunch launch(boxes, slices, cluster, kThreads,
                       CarryTiles<arch::BuildTag<arch::Build{arch::kArch}>>::kBytes);
  return launch.capacity(kernel, resident);
}

template <int Depth, int Share, int Window, int Stamp>
cudaError_t launch(const ScheduleInputs& args, unsigned boxes, unsigned slices, bool dependent,
                   cudaStream_t stream) {
  constexpr auto kernel = carry_kernel<arch::kArch, Depth, Share, Window, Stamp>;
  ClusterLaunch launch(boxes, slices, args.cluster, kThreads,
                       CarryTiles<arch::BuildTag<arch::Build{arch::kArch}>>::kBytes);
  auto& config = launch.config;
  const auto status = launch.configure(kernel);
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
