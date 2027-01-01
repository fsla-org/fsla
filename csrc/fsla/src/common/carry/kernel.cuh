// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The resident Blackwell carry CTA (docs/specs/kernels/carry/blackwell.md).
#pragma once
#include "common/atoms/registers.cuh"

#include <cuda_runtime.h>

#include "common/carry/team.cuh"
#include "common/carry/state.cuh"
#include "common/carry/cluster.cuh"
#include "common/stamp_rows.cuh"
#include "common/select.cuh"
#include "common/smem_layout.cuh"
#include "plan/carry_layout.h"

namespace fsla::carry::blackwell {

using Teams = plan::CarryBlock::Teams;
inline constexpr int kThreads = Teams::kWarps * ops::kBallotLanes;
struct OperandStages;

template <class Bt>
using CarryTiles =
    SmemLayout<Bt, 1, Reserved<CarryPrefix, uint4, Layout::kFixedBytes / sizeof(uint4)>,
               Reserved<WorkerScratch, WorkerScratch, Layout::kSchedulers>,
               Rest<OperandStages, uint4>>;

template <int kCc, int Levels, int Share, int Window, class Arguments>
__device__ __forceinline__ void execute(const Arguments& args) {
  constexpr bool Scan = !std::is_same_v<Arguments, ScheduleInputs>;
  constexpr bool Reverse = std::is_same_v<Arguments, pullback::ReverseInputs>;
  using Team = Worker<Levels, Share, Arguments>;
  using Image = typename Team::Image;
  //: @region entry
  using Tiles = CarryTiles<arch::BuildTag<arch::Build{kCc}>>;
  static_assert(Tiles::kBytes >= Layout::kRequiredBytes);
  static_assert(Window == Layout::kMaskWords * ops::kBallotLanes);
  auto& arena = *reinterpret_cast<CarryPrefix*>(Tiles::template get<CarryPrefix>());
  const unsigned thread = threadIdx.x;
  const unsigned warp = ops::warp_uniform(thread / ops::kBallotLanes);
  const unsigned lane = thread % ops::kBallotLanes;
  const unsigned windows = (args.tokens + Window - 1) / Window;
  const bool boundary = [&] {
    if constexpr (Reverse)
      return args.adjoint != nullptr;
    else
      return args.entry != nullptr;
  }();
  const unsigned fresh = !boundary;
  const ScanClock clock{windows, boundary};

  using Shape = plan::CarryShapeLayout<Share>;
  ops::dependents_launch();
  if (!warp) ops::reserve_tensor<FoldTiles::kColumns>(ops::smem_addr(&arena.tensor));
  static_assert(Tiles::template offset<WorkerScratch>() == Layout::kFixedBytes);
  static_assert(Tiles::template offset<OperandStages>() == Layout::kOperandBase);
  auto* scratch = Tiles::template get<WorkerScratch>();
  arena.ring.initialize(scratch, thread, Teams::kTeamWarps);
  if (thread < Layout::kReadTeams) arena.stage[thread].initialize();

  if (thread < Layout::kReadTeams * Layout::kStreamWarps)
    arena.readers[thread / Layout::kStreamWarps].initialize(thread % Layout::kStreamWarps);

  ops::dependency_wait();
  ops::rendezvous();
  const auto log = [](unsigned n) { return unsigned(ops::last_set(n)); };
  const auto& plan = args.records[blockIdx.x >> args.box_bits];
  const auto& record = [&]() -> const fsla::plan::CarryPlan& {
    if constexpr (Scan)
      return plan.geometry;
    else
      return plan;
  }();
  if (warp == 0 && !lane)
    arena.traversal[0] = MaskBox::at<Levels, false>(args, record, blockIdx.x, log);
  if (warp == 1 && !lane)
    arena.traversal[1] = MaskBox::at<Levels, true>(args, record, blockIdx.x, log);
  if (warp == 2 && !lane) arena.mapping = StateMap::of<Levels>(record, log);
  if (warp == 3 && !lane) {
    arena.route = record.route;
    if constexpr (Scan) arena.scan = plan.scan;
  }
  if (!thread) {
    const unsigned group = windows > fresh ? record.group : 1u;
    arena.publication.initialize(
        group, blockIdx.x & (args.cluster - group),
        Scan ? Shape::kVolume * (2 * Share + sizeof(float)) : Shape::kImageBytes);
  }
  ops::mbar_init_fence();
  if (warp < Teams::kDigits && warp >= Layout::kSchedulers) {
    const unsigned worker = warp - Layout::kSchedulers;
    FoldTiles::clear<Reverse>(arena.tensor, worker / Layout::kStreamWarps,
                              worker % Layout::kStreamWarps);
  }
  ops::rendezvous();
  if (args.cluster > 1) ops::cluster_rendezvous();
  const auto& route = arena.route;
  const unsigned fragment = log(route.fragment);
  const FoldGeometry geometry{route.volume >> fragment, log(route.fold) - fragment, route.banks};
  if (!Reverse && thread < 4 * 16 * 8) {
    const unsigned k = (thread / 8) % 16;
    const unsigned col = 2 * (thread / 128) + (((k >> 1) ^ (k >> 3)) & 1);
    auto* selectors = reinterpret_cast<unsigned short*>(Tiles::template get<CarryPrefix>());
    selectors[FoldTiles::kSelectors / 2 + thread] = (thread % 8 == col) ? 0x3f80 : 0;
  }
  ops::async_fence();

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
                                                       Scan ? Layout::kPacket : route.band);
  uint4 origins{};
  if (thread < geometry.destinations()) {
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
    origins = {offset(0), offset(1), offset(2), offset(3)};
    arena.fold_origins[thread] = origins;
  }
  if (!warp) {
    unsigned valid = args.tokens;
    if constexpr (Reverse) valid = args.logical;
    const bool consecutive = !args.deposit_masked && valid == windows * Window;
    const auto bits =
        ops::lane_broadcast(FoldSupply::distinctions(geometry, origins, consecutive), 0);
    if (thread < Teams::kRoleWarps) {
      const unsigned team = thread / Layout::kStreamWarps;
      const unsigned rank = thread % Layout::kStreamWarps;
      const auto supply = FoldSupply::bind(bits, team, rank);
      auto& edges = service_edges(arena, team, rank);
      static_for<6>([&](auto i) { edges.raw[i].initialize(1, supply.readers); });
      static_for<2>([&](auto i) { edges.scale[i].initialize(1, 1); });
      Team::prepare(arena, scratch[team], geometry, team, rank, supply.owner);
    }
    ops::mbar_init_fence();
  }
  if (thread < (route.volume >> log(route.band))) {
    if constexpr (Scan) {
      const auto rect = thread & (arena.scan.rectangles - 1);
      const auto list = thread >> log(arena.scan.rectangles);
      const Rectangle order{arena.scan.leading_lines, arena.scan.height};
      arena.bands[thread].x =
          DigitProjection<Levels, 16>::origin(arena.traversal[1], order.origin(rect), list);
    } else {
      const unsigned y = thread * route.band;
      arena.bands[thread] = read_entry<Levels>(arena.traversal[1], y >> log(route.read),
                                               y & (route.read - 1), route.band);
    }
  }
  const unsigned segment = min(route.read, Shape::kSegment);
  if (!Scan && thread < (route.volume >> log(segment)))
    arena.descriptors[thread] =
        ReadImage<Share>::seed(thread, segment)
        + ops::MatrixDescriptor::local_line(ops::smem_addr(&arena) + Layout::kPrefixBytes);
  if (warp < Teams::kDigits && warp >= Layout::kSchedulers && windows > fresh) {
    const auto map = arena.mapping;
    const unsigned local = blockIdx.x & (arena.publication.group - 1);
    const unsigned x = thread - Layout::kSchedulers * ops::kBallotLanes;
    const unsigned bits = log(min(arena.route.read, Shape::kSegment));
    constexpr unsigned rows = Layout::kWorkers * ops::kBallotLanes;
    static_for<Shape::kVolume / rows>([&](auto j) {
      if constexpr (Scan) {
        const auto leaf = x + j * rows;
        if (leaf < route.volume) Image::template bind<Levels>(arena, local, leaf);
      } else
        Image::template bind<Levels>(arena, map, local, x + j * rows, bits);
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
    Team service{arena, scratch[team],       team,   warp % Layout::kStreamWarps, lane, blockIdx.y,
                 args,  ops::elect_issuer(), scratch};
    const StateOwner<Share, Image> owner{physical, service.rank, lane, blockIdx.y};
    const auto state = [&](auto input) {
      constexpr bool Import = decltype(input)::value;
      if constexpr (Reverse) {
        pullback::Adjoint<Levels, Share, Image> adjoint{args, owner, arena};
        if (boundary) adjoint.template channels<Import>();
        if constexpr (Import)
          adjoint.template mass<pullback::Action::kInit>();
        else
          adjoint.template mass<pullback::Action::kExit>();
      } else {
        const auto plane = StatePlane::of<Levels>(args, arena.traversal[0]);
        plane.template transfer<Import, Levels>(args, owner, arena.mapping, arena);
      }
    };
    if (boundary || Reverse) {
      if constexpr (R != Role::kDigits) state(std::true_type{});
      service.join_workers();
    }
    service.template run<R>(windows, fresh, physical);
    if constexpr (R != Role::kDigits) {
      const bool save = [&] {
        if constexpr (Reverse)
          return boundary;
        else
          return args.exit != nullptr;
      }();
      if (save) {
        ops::after_tensor_handoff();
        state(std::false_type{});
      }
    }
  };
  // The two value and two expansion groups also own state I/O. The
  // two digit groups only participate in its phase joins.
  //: Scan digit ranks return an extra grant to their matching group.
  //: Ascending keeps the rectangle live and descending stages signed seeds.
  constexpr int extra = Teams::kRegisters - Teams::kValueGrant;
  constexpr int digits = Teams::kDigitGrant - (Scan ? extra : 0);
  constexpr int values = Reverse ? Teams::kRegisters : Teams::kValueGrant;
  constexpr int compute = Teams::kComputeGrant + (Scan && !Reverse ? extra : 0);
  static_assert(digits + values + compute
                == Teams::kDigitGrant + Teams::kValueGrant + Teams::kComputeGrant);
  if (warp >= Teams::kDigits) {
    ops::registers_down<digits>();
    serve(std::integral_constant<Role, Role::kDigits>{});
  } else if (warp >= Teams::kValues && warp < Teams::kExpand) {
    if constexpr (values < Teams::kRegisters) ops::registers_down<values>();
    serve(std::integral_constant<Role, Role::kValues>{});
  } else if (warp >= Teams::kExpand) {
    ops::registers_up<compute>();
    serve(std::integral_constant<Role, Role::kExpand>{});
  } else {
    ops::registers_up<Teams::kComputeGrant>();
    Scheduler scheduler{arena, {page(warp), warp, lane}};
    const WindowPhases phases{warp, unsigned(ops::warp_uniform(route.workers)), fresh};
    const auto step = phases.folds() ? 1u : 2u;
#pragma unroll 1
    for (unsigned visit = step * fresh; visit < 2 * windows; visit += step) {
      const auto width = visit & 1 ? phases.folders : Layout::kSchedulers;
      if (Scan && (visit & 1) && !clock.deposit(visit / 2)) continue;
      const auto position = clock.position(visit, Reverse);
      scheduler.phase<Levels, Reverse>(args, geometry, position, warp, width);
    }
  }
  //: @region exit
  ops::before_tensor_handoff();
  ops::rendezvous();
  ops::after_tensor_handoff();
  if (args.cluster > 1) ops::cluster_rendezvous();
  if (!warp) ops::release_tensor<FoldTiles::kColumns>(arena.tensor);
}

template <class Kernel>
cudaError_t cluster_capacity(Kernel kernel, unsigned boxes, unsigned slices, unsigned cluster,
                             int* resident) {
  ClusterLaunch launch(boxes, slices, cluster, kThreads,
                       CarryTiles<arch::BuildTag<arch::Build{arch::kArch}>>::kBytes);
  return launch.capacity(kernel, resident);
}

template <class Kernel, class Arguments>
cudaError_t launch_team(Kernel kernel, const char* name, const Arguments& args, unsigned boxes,
                        unsigned slices, bool dependent, cudaStream_t stream) {
  ClusterLaunch launch(boxes, slices, args.cluster, kThreads,
                       CarryTiles<arch::BuildTag<arch::Build{arch::kArch}>>::kBytes);
  auto& config = launch.config;
  const auto status = launch.configure(kernel);
  if (status != cudaSuccess) return status;
  auto& attribute = launch.attributes[config.numAttrs++];
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = dependent;
  config.stream = stream;
  return stamp_rows::launch_kernel<0>(config, kernel, name, args);
}

}  // namespace fsla::carry::blackwell
