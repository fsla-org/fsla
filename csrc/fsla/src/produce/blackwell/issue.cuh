// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One lane orders every tensor step of the CTA (docs/guides/blackwell/producer.md).
#pragma once

#include <cuda_runtime.h>

#include "common/atoms/barrier.cuh"
#include "common/atoms/mma.cuh"
#include "common/atoms/warp.cuh"
#include "common/static_for.cuh"
#include "produce/blackwell/place.cuh"
#include "produce/blackwell/storage.cuh"

namespace fsla::produce::blackwell {

template <class Bt>
struct Issue {
  using S = Storage<Bt>;
  //: FIXED by a stage's 64 of the hidden width, 16 a step.
  static constexpr int kSteps = Layout::kStageK / Layout::kStepK;
  //: FIXED by a step's two 16-byte lines of a swizzled operand row.
  static constexpr unsigned kStepLines = Layout::kStepK * sizeof(__nv_bfloat16) / S::kLine;

  __host__ __device__ static constexpr ops::MatrixDescriptor step(ops::MatrixDescriptor first,
                                                                  unsigned k) {
    return {first.value + k * kStepLines};
  }

  //: @region issue
  __device__ __forceinline__ static void run(const Arguments& args, ControlBlock& edges,
                                             OperandBlock& operands, const Run& run,
                                             unsigned tensor) {
    const bool issuer = ops::elect_issuer();
    const ops::SmemAddr stages = S::stages();
    const unsigned slot_bytes = args.layout.slot_bytes(args.blocks);
    const unsigned zeros = S::line(ops::smem_addr(operands.zeros));
    const unsigned ones = S::line(ops::smem_addr(operands.ones));
    const auto one = ops::MatrixDescriptor::k_planes(ones, zeros - ones);
    //: `g` counts the run's tiles, pair after pair: every hand-off of a tile runs on across a pair's end.
    unsigned index = 0, lap = 0, pace = 0, g = 0;

#pragma unroll 1
    for (int p = 0; p < run.pairs; ++p) {
      const Place at = run.pair(args, p);
#pragma unroll 1
      for (int c = 0; c < args.layout.tiles; ++c, ++g) {
        const auto& tile = args.layout.tile[c];
        auto& lines = edges.bias[g & 1];
        const unsigned biases = S::line(ops::smem_addr(operands.bias[g & 1]));
        const auto bias = ops::MatrixDescriptor::k_planes(biases, zeros - biases);
        const auto instruction = ops::TensorInstruction::bf16_shared(tile.n, Layout::kBlockTokens);
        ops::mbar_wait_suspended(ops::smem_addr(&lines.ready), (g >> 1) & 1);
#pragma unroll 1
        for (int s = 0; s < args.stages; ++s) {
          auto& slot_edges = edges.slot[index];
          const ops::SmemAddr slot = stages + index * slot_bytes;
          const auto weights =
              ops::MatrixDescriptor::k(S::line(slot + args.blocks * S::kBlockBytes));
          ops::mbar_wait_suspended(ops::smem_addr(&slot_edges.ready), lap & 1);

          static_for<Layout::kMaxBlocks>([&](auto b) {
            constexpr int kBlock = decltype(b)::value;
            auto& accumulator = edges.accumulator[kBlock];
            const ops::TensorAddress d{Tensor::accumulator(tensor, kBlock)};
            const bool live = issuer && kBlock < at.live;
            if (s == 0) {
              if (g) {
                ops::mbar_wait_suspended(ops::smem_addr(&accumulator.released), (g - 1) & 1);
                ops::after_tensor_handoff();
              }
              ops::tensor_mma_shared(d, one, bias, instruction, false, live);
            }
            const auto hidden = ops::MatrixDescriptor::k(S::line(slot + kBlock * S::kBlockBytes));
            static_for<kSteps>([&](auto k) {
              ops::tensor_mma_shared(d, step(hidden, decltype(k)::value),
                                     step(weights, decltype(k)::value), instruction, true, live);
            });
            if (s == args.stages - 1)
              ops::commit_tensor(ops::smem_addr(&accumulator.ready), issuer);
          });
          if (s == 0) ops::commit_tensor(ops::smem_addr(&lines.released), issuer);
          ops::commit_tensor(ops::smem_addr(&slot_edges.released), issuer);
          auto& beat = edges.pace[pace % kPaces];
          if (pace >= kPaces) {
            ops::mbar_wait_suspended(ops::smem_addr(&beat.released),
                                     ((pace >> kPaceShift) - 1) & 1);
          }
          ops::commit_tensor(ops::smem_addr(&beat.ready), issuer);
          ++pace;
          if (++index == static_cast<unsigned>(args.ring)) {
            index = 0;
            ++lap;
          }
        }
      }
    }
  }
};

}  // namespace fsla::produce::blackwell
