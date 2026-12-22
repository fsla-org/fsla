// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The Blackwell producer's CTA and its launch (docs/specs/kernels/producer/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/reduce.cuh"
#include "common/atoms/registers.cuh"
#include "common/atoms/tensor.cuh"
#include "common/select.cuh"
#include "produce/blackwell/decode_arm.cuh"
#include "produce/blackwell/issue.cuh"
#include "produce/blackwell/launch.cuh"
#include "produce/blackwell/solver.cuh"
#include "produce/blackwell/supply.cuh"

namespace fsla::produce::blackwell {

//: @region density
//: The last CTA of the launch turns each count into its density byte: the 256ths of the level's digits that are
//: live, rounded to the nearest, less one (docs/specs/interface/density.md).
__device__ __forceinline__ void write_density(const Arguments& args) {
#pragma unroll 1
  for (int side = 0; side <= args.terms; ++side) {
#pragma unroll 1
    for (int level = 0; level < args.levels; ++level) {
      unsigned byte = args.declared[side][level];
      const unsigned row = args.count_row[side][level];
      if (row != kNoCount) {
        //: FIXED by the byte's 256 steps: the whole doubled totals the count's 512ths and a half hold.
        const std::uint64_t total = args.planes << ops::last_set(args.aligned[level]);
        const std::uint64_t scaled = (args.counts[row] << 9) + total;
        std::uint64_t taken = 0;
        unsigned parts = 0;
#pragma unroll 1
        for (int bit = 8; bit >= 0; --bit) {
          const std::uint64_t more = taken + (total << (bit + 1));
          const bool fits = more <= scaled;
          taken = fits ? more : taken;
          parts += fits ? 1u << bit : 0u;
        }
        byte = (parts < 1 ? 1u : parts > 256 ? 256u : parts) - 1;
      }
      const int plane = side == 0 ? args.terms : side - 1;
      args.density[plane * args.levels + level] = static_cast<std::uint8_t>(byte);
    }
  }
}

//: The CTA of every call but a decode call.
template <class Bt, int Residues>
__device__ __forceinline__ void prefill_cta(const Arguments& args, int thread, unsigned block) {
  using S = Storage<Bt>;
  using Tiles = typename S::Tiles;

  //: @region entry
  const int warp = ops::warp_uniform(thread / ops::kBallotLanes);
  const int lane = thread % ops::kBallotLanes;
  const Run run = Run::of(args, block);
  auto& edges = *Tiles::template get<Controls>();
  auto& operands = *Tiles::template get<Operands>();
  const bool issues = warp == kIssuer, supplies = warp == kSupply;
  if (issues) ops::reserve_tensor<kTensorColumns>(ops::smem_addr(&edges.tensor_base));
  init_handoffs(edges, thread);
  if (thread < Layout::kBlockTokens) {
    //: FIXED by BF16's one in a line's first three elements, a bias's three pieces.
    ops::store_shared_vec16(ops::smem_addr(&operands.ones[thread]),
                            uint4{0x3f803f80u, 0x3f80u, 0u, 0u});
  } else {
    ops::store_shared_vec16(ops::smem_addr(&operands.zeros[thread - Layout::kBlockTokens]),
                            uint4{0u, 0u, 0u, 0u});
  }
  ops::async_fence();
  ops::rendezvous();
  const unsigned tensor = edges.tensor_base;

  //: The lanes' branch is laid out first: the first role branch of a kernel is compiled at its entry's count,
  //: whatever count it raises itself to.
  if (warp >= kSolvers) {
    ops::registers_down<kLaneRegisters>();
    //: The warpgroup's other two warps have no role.
    if (issues) Issue<Bt>::run(args, edges, operands, run, tensor);
    if (supplies) Supply<Bt>::run(args, edges, operands, run, lane);
  } else {
    ops::registers_up<kSolverRegisters>();
    Solver<Bt, Residues>::run(args, edges, run, tensor, warp, lane);
  }

  //: @region exit
  ops::rendezvous();
  if (issues) ops::release_tensor<kTensorColumns>(tensor);
  const int joined = ops::atom_global_add_acq_rel_if(
      reinterpret_cast<int*>(args.counts + args.layout.rows), 1, thread == 0, 0);
  if (thread == 0 && static_cast<std::uint64_t>(joined) + 1 == args.ctas) write_density(args);
}

//: The threads of an arm's CTA and its shared memory: the decode form's, or the form of every other call.
template <class Bt, int Decode>
struct ArmShape {
  static constexpr int kThreads = Decode != 0 ? DecodeForm::kThreads : blackwell::kThreads;
  static constexpr std::int64_t kBytes =
      Decode != 0 ? DecodeStorage<Bt>::Tiles::kBytes : Storage<Bt>::Tiles::kBytes;
};

template <int kCc, int Residues, int Decode, int Stamp>
__global__ __launch_bounds__(Decode != 0 ? DecodeForm::kThreads : kThreads, 1) void produce_kernel(
    const __grid_constant__ typename ArgumentsOf<Decode>::Type args) {
  using Bt = arch::BuildTag<arch::Build{kCc}>;
  const int thread = static_cast<int>(threadIdx.x);
  if constexpr (Decode != 0) {
    DecodeCursor<Stamp> stamps;
    stamps.open(blockIdx, gridDim, blockDim, threadIdx);
    decode_cta<Bt, Stamp>(args, thread, blockIdx.x, stamps);
  } else {
    prefill_cta<Bt, Residues>(args, thread, blockIdx.x);
  }
}

template <int Residues, int Decode, int Stamp>
cudaError_t launch_arm(const typename ArgumentsOf<Decode>::Type& args, unsigned blocks,
                       cudaStream_t stream) {
  using Shape = ArmShape<arch::BuildTag<arch::Build{arch::kArch}>, Decode>;
  constexpr auto kernel = produce_kernel<arch::kArch, Residues, Decode, Stamp>;
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(Shape::kBytes));
  if (status != cudaSuccess) return status;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(blocks);
  config.blockDim = dim3(Shape::kThreads);
  config.dynamicSmemBytes = Shape::kBytes;
  config.stream = stream;
  //: A stamped arm's rows are bound on its stream before it, and say whether its site launches it now.
  if constexpr (Stamp > 0) {
    if (!stamp_rows::bind(stream, "produce_kernel", config.gridDim, Shape::kThreads,
                          DecodeStamps::kCap))
      return cudaSuccess;
  }
  return cudaLaunchKernelEx(&config, kernel, args);
}

}  // namespace fsla::produce::blackwell

#define FSLA_PRODUCE_ARM_DEFINE(Index, Residues, Decode, Stamp)                                 \
  template cudaError_t fsla::produce::blackwell::launch_arm<Residues, Decode, Stamp>(           \
      const fsla::produce::blackwell::ArgumentsOf<Decode>::Type&, unsigned, cudaStream_t);
