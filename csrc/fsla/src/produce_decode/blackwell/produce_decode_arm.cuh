// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One projection and solve for each decode unit.
#pragma once

#include "common/atoms/registers.cuh"
#include "common/select.cuh"
#include "produce_decode/blackwell/project.cuh"
#include "produce_decode/blackwell/solve.cuh"

namespace fsla::produce_decode::blackwell {

//: @region entry
//: The decode CTA: the supply stages its units' operands ahead, the projectors step each stage as it lands, and a
//: unit's solve runs under the next unit's projection. `stamps` is the warp's cursor at the arm's stamp level, opened
//: at the kernel's entry: a tile's first units are stamped, a role's phases and its waits at the two hand-offs.
template <class Bt, int Stamp>
__device__ __forceinline__ void decode_cta(const DecodeArguments& args, int thread, unsigned block,
                                           DecodeCursor<Stamp>& stamps) {
  using F = DecodeForm;
  using S = DecodeStorage<Bt>;
  using T = DecodeStamps;
  const int warp = ops::warp_uniform(thread / F::kLanes);
  const int lane = thread % F::kLanes;
  stamps.stamp(warpline::kPhaseBegin, T::kEntry);
  const DecodePlace place = DecodePlace::of(args, block);
  auto& edges = *S::Tiles::template get<DecodeControls>();
  if (warp == F::kSupply) {
    if (lane < F::kMaxRing) {
      ops::mbar_init(ops::smem_addr(&edges.stage[lane].ready), 1);
      ops::mbar_init(ops::smem_addr(&edges.stage[lane].released), F::kProjectors);
    }
    ops::async_fence();
    ops::warp_sync();
    ops::rendezvous_arrive(DecodeEdge::kEntry, F::kThreads);
  } else {
    ops::rendezvous_group(DecodeEdge::kEntry, F::kThreads);
  }

  //: A unit's hand-off to the solvers is a named barrier: a waiting warp is parked, and issues nothing.
  int at = 0;
  bool reused = false;
  if (warp >= F::kFirstSolver) {
    constexpr int kRegisters = Stamp > 0 ? F::kStampedSolverRegisters : F::kSolverRegisters;
    ops::registers_down<kRegisters>();
    stamps.stamp(warpline::kPhaseBegin, T::kAwait);
#pragma unroll 1
    for (int i = 0; i < place.units; ++i) {
      const auto& unit = args.unit[place.first + i];
      const bool marked = i < T::kUnits;
      stamps.stamp(warpline::kWaitBegin, T::kSums, marked);
      ops::rendezvous_group(DecodeEdge::ready(at), F::kHandoffThreads);
      stamps.waited(marked);
      stamps.stamp(warpline::kWaitEnd, T::kSums, marked);
      stamps.stamp(warpline::kPhaseBegin, T::kSolve, marked);
      DecodeSolve<Bt>::run(args, unit, place, S::slot(args, at), DecodeEdge::released(at),
                           warp - F::kFirstSolver, lane);
      stamps.stamp(warpline::kPhaseBegin, T::kAwait, marked);
      at = at + 1 == F::kSlots ? 0 : at + 1;
    }
  } else {
    DecodeRing ring;
    bool leader = false;
    int primed = 0;
    //: Before the first warpgroup takes its registers, supply can issue up to one ring of copies.
    //: Waiting for a release here would depend on projectors still waiting at the grant.
    if (warp == F::kSupply) {
      leader = ops::elect_issuer();
      stamps.stamp(warpline::kPhaseBegin, T::kSupply);
      primed = args.copies < args.ring ? args.copies : args.ring;
      DecodeSupply<Bt>::issue(args, edges, args.unit[place.first], place, 0, 0, primed, leader,
                              ring, stamps, true);
    }
    ops::registers_up<F::kProjectorRegisters>();
    if (warp == F::kSupply) {
#pragma unroll 1
      for (int i = 0; i < place.units; ++i) {
        const auto& unit = args.unit[place.first + i];
#pragma unroll 1
        for (int pass = 0; pass < unit.passes; ++pass) {
          DecodeSupply<Bt>::issue(args, edges, unit, place, pass, primed, args.copies, leader, ring,
                                  stamps, i < T::kUnits);
          primed = 0;
        }
      }
    } else {
#pragma unroll 1
      for (int i = 0; i < place.units; ++i) {
        const bool marked = i < T::kUnits;
        //: A slot's next unit waits for the solvers of the unit before it there.
        if (reused) ops::rendezvous_group(DecodeEdge::released(at), F::kHandoffThreads);
        stamps.stamp(warpline::kPhaseBegin, T::kProject, marked);
        DecodeProject<Bt>::run(args, edges, args.unit[place.first + i], S::slot(args, at),
                               place.head, warp, lane, args.batch - place.sequence > F::kOctet,
                               ring, stamps, marked);
        ops::publish_fence();
        ops::rendezvous_arrive(DecodeEdge::ready(at), F::kHandoffThreads);
        stamps.stamp(warpline::kArrive, T::kSums, marked);
        stamps.stamp(warpline::kPhaseBegin, T::kAwait, marked);
        at = at + 1 == F::kSlots ? 0 : at + 1;
        reused = reused || at == 0;
      }
    }
  }
  stamps.close();
}

template <int kCc, int Stamp>
__global__ __launch_bounds__(DecodeForm::kThreads, 1) void produce_decode_kernel(
    const __grid_constant__ DecodeArguments args) {
  using Bt = arch::BuildTag<arch::Build{kCc}>;
  const int thread = static_cast<int>(threadIdx.x);
  ops::dependents_launch();
  DecodeCursor<Stamp> stamps;
  stamps.open(blockIdx, gridDim, blockDim, threadIdx);
  decode_cta<Bt, Stamp>(args, thread, blockIdx.x, stamps);
}

template <int Stamp>
cudaError_t launch_arm(const DecodeArguments& args, unsigned blocks, cudaStream_t stream) {
  using Bt = arch::BuildTag<arch::Build{arch::kArch}>;
  constexpr auto kernel = produce_decode_kernel<arch::kArch, Stamp>;
  constexpr auto bytes = DecodeStorage<Bt>::Tiles::kBytes;
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(bytes));
  if (status != cudaSuccess) return status;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(blocks);
  config.blockDim = dim3(DecodeForm::kThreads);
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  return stamp_rows::launch_kernel<Stamp, DecodeStamps::kCap>(config, kernel,
                                                              "produce_decode_kernel", args);
}

}  // namespace fsla::produce_decode::blackwell

#define FSLA_PRODUCE_DECODE_ARM_DEFINE(Index, Stamp) \
  template cudaError_t fsla::produce_decode::blackwell::launch_arm<Stamp>(const fsla::produce_decode::blackwell::DecodeArguments&, unsigned, cudaStream_t);
