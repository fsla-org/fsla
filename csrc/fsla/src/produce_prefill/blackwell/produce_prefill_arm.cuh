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
#include "common/stamp_rows.cuh"
#include "produce_prefill/blackwell/issue.cuh"
#include "produce_prefill/blackwell/launch.cuh"
#include "produce_prefill/blackwell/solver.cuh"
#include "produce_prefill/blackwell/supply.cuh"

namespace fsla::produce_prefill::blackwell {

//: @region density
//: The last run of a writer assigns a lane to each side and level. Tied reads use the write count.
__device__ __forceinline__ void write_density(const Arguments& args, unsigned writer, int lane) {
  constexpr int kLevels = Layout::kMaxLevels;
  const int level = lane % kLevels;
  if (level >= args.levels) return;
  const auto* counts = args.writer_counts(writer);
  auto* density = args.density + std::uint64_t{writer} * (args.terms + 1) * args.levels;
  constexpr int kSidesPerWarp = ops::kBallotLanes / kLevels;
#pragma unroll
  for (int first = 0; first < kSides; first += kSidesPerWarp) {
    const int side = first + lane / kLevels;
    if (side > args.terms) return;
    unsigned byte = args.declared[side][level];
    const unsigned row = args.count_row[side][level];
    if (row != kNoCount) {
      //: FIXED by the byte's 256 steps: the whole doubled totals the count's 512ths and a half hold.
      const std::uint64_t total = static_cast<std::uint64_t>(args.tokens)
                                  << ops::last_set(args.aligned[level]);
      const std::uint64_t scaled = (counts[row] << 9) + total;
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
    density[plane * args.levels + level] = static_cast<std::uint8_t>(byte);
  }
}

//: The CTA of every call but a decode call.
template <class Bt, int SaveForBackward>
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
    Solver<Bt, SaveForBackward>::run(args, edges, run, tensor, warp, lane);
  }

  //: @region exit
  ops::rendezvous();
  if (issues) ops::release_tensor<kTensorColumns>(tensor);
  if (warp == 0) {
    const unsigned writer = run.batch * args.heads + run.head;
    auto* join = reinterpret_cast<int*>(args.writer_counts(writer) + args.layout.rows);
    const int joined = ops::atom_global_add_acq_rel_if(join, 1, lane == 0, 0);
    //: Publish lane zero's acquire to all lanes that read this writer's completed counts.
    ops::warp_sync();
    if (static_cast<unsigned>(ops::lane_broadcast(joined, 0)) + 1 == args.run.value)
      write_density(args, writer, lane);
  }
}

template <int kCc, int save_for_backward>
__global__ __launch_bounds__(kThreads, 1) void produce_prefill_kernel(
    const __grid_constant__ Arguments args) {
  using Bt = arch::BuildTag<arch::Build{kCc}>;
  const int thread = static_cast<int>(threadIdx.x);
  prefill_cta<Bt, save_for_backward>(args, thread, blockIdx.x);
}

template <int SaveForBackward>
cudaError_t launch_arm(const Arguments& args, unsigned blocks, cudaStream_t stream) {
  using Bt = arch::BuildTag<arch::Build{arch::kArch}>;
  constexpr auto kernel = produce_prefill_kernel<arch::kArch, SaveForBackward>;
  constexpr auto bytes = Storage<Bt>::Tiles::kBytes;
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(bytes));
  if (status != cudaSuccess) return status;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(blocks);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  return stamp_rows::launch_kernel<0>(config, kernel, "produce_prefill_kernel", args);
}

}  // namespace fsla::produce_prefill::blackwell

#define FSLA_PRODUCE_PREFILL_ARM_DEFINE(Index, SaveForBackward) \
  template cudaError_t fsla::produce_prefill::blackwell::launch_arm<SaveForBackward>(const fsla::produce_prefill::blackwell::Arguments&, unsigned, cudaStream_t);
