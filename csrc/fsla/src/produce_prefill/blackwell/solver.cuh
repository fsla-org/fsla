// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A solver warp's tiles: the hand-over of its lane quarter and the solve of the rows it holds
// (docs/guides/blackwell/producer.md).
#pragma once

#include <cuda_runtime.h>

#include "common/atoms/barrier.cuh"
#include "common/atoms/tensor.cuh"
#include "produce_prefill/blackwell/solve.cuh"

namespace fsla::produce_prefill::blackwell {

template <class Bt, int Residues>
struct Solver {
  //: @region gains
  //: A token's gains from the head's first tile: the softplus of each gain column's sum with its bias.
  __device__ __forceinline__ static void gains(const Arguments& args, const Place& place,
                                               const Token& at, ops::TensorAddress quarter,
                                               Held& held) {
    const Chunk low = ops::read_tensor_run(quarter), high = ops::read_tensor_run(quarter + kChunk);
    ops::tensor_reads_done();
    const int count = args.layout.gains;
    const float* bias = args.gain_bias + place.head * count;
    float offset[Layout::kMaxGains];
    static_for<Layout::kMaxGains>([&](auto k) {
      constexpr int kSlot = decltype(k)::value;
      offset[kSlot] = bias[kSlot < count ? kSlot : count - 1];
    });
    static_for<Layout::kMaxGains>([&](auto k) {
      constexpr int kSlot = decltype(k)::value;
      const float sum = kSlot < kChunk ? low.values[kSlot % kChunk] : high.values[kSlot % kChunk];
      const float value = softplus(sum + offset[kSlot]);
      held.gain[kSlot] = value;
      if constexpr (Residues != 0) {
        const unsigned index = (at.plane * count + kSlot) * args.tokens + at.token;
        ops::store_global_u32_if(ops::gather_wide(args.gains, index, sizeof(float)),
                                 __float_as_uint(at.token < args.input_tokens ? value : 0.0f),
                                 at.output && kSlot < count);
      }
    });
  }

  //: @region handover
  //: A finished accumulator's lane quarter: the rows left in it and the values swept where they are, then the held
  //: rows' loads, which free it.
  __device__ __forceinline__ static void take(const Arguments& args, const Place& place,
                                              const Token& at, ops::TensorAddress quarter,
                                              const plan::ProduceTile& tile, int index,
                                              Held& held) {
    ops::after_tensor_handoff();
    if (index == 0 && args.layout.gains != 0) gains(args, place, at, quarter, held);
    const int end = tile.first_row + tile.rows;
    //: Skip each scan when the launch has no rows of that kind on this tile.
    const int first_in_place = tile.rows == tile.held_rows ? end : tile.first_row;
#pragma unroll 1
    for (int r = first_in_place; r < end; ++r) {
      const auto& row = args.layout.row[r];
      if (row.slot == Layout::kInPlace)
        Row<Residues>::run(args, Job::of(args, r), at, held, InTensor{quarter + row.column});
    }
    if (tile.has_values) store_values(args, place, at, InTensor{quarter + tile.values});
    //: Every chunk is loaded, a tile's held rows or not: none outlives a tile.
    static_for<Layout::kChunks>([&](auto m) {
      held.chunk[decltype(m)::value] =
          ops::read_tensor_run(quarter + tile.column[decltype(m)::value]);
    });
    ops::tensor_reads_done();
    const int first_tail = args.partial[index] ? tile.first_row : end;
#pragma unroll 1
    for (int r = first_tail; r < end; ++r) {
      const auto& row = args.layout.row[r];
      const int last = Layout::chunks(row.width) - 1;
      const int valid = row.width - last * kChunk;
      if (row.slot == Layout::kInPlace || valid == kChunk) continue;
      segment_of<Layout::kChunks>(
          row.slot + last, [&](auto m) { mask_tail(held.chunk[decltype(m)::value], valid); });
    }
    ops::before_tensor_handoff();
  }

  //: @region rows
  //: The rows a thread holds, each solved and stored.
  __device__ __forceinline__ static void rows(const Arguments& args, const Token& at, Held& held,
                                              int next, int end) {
#pragma unroll 1
    for (; next < end; ++next) {
      const auto& row = args.layout.row[next];
      if (row.slot == Layout::kInPlace) continue;
      //: A row's passes each walk its chunks: its chunk count and its first chunk stay in registers across them.
      Job job = Job::of(args, next);
      job.chunks = ops::opaque(job.chunks);
      Row<Residues>::run(args, job, at, held,
                         InRegisters{held, ops::opaque(static_cast<int>(row.slot))});
    }
  }

  //: @region solver
  __device__ __forceinline__ static void run(const Arguments& args, ControlBlock& edges,
                                             const Run& run, unsigned tensor, int warp, int lane) {
    const int block = warp / kBlockWarps;
    const ops::TensorAddress quarter{Tensor::quarter(tensor, warp)};
    auto& accumulator = edges.accumulator[block];
    //: The token and the liveness are the held tile's: its rows are solved under the next tile's stages, the next
    //: pair's first tile among them.
    Token at = Token::of(args, run.pair(args, 0), warp, lane);
    bool live = false;
    Held held;
    int next = 0, end = 0, pair = 0, c = 0;
    //: `g` counts the run's tiles, pair after pair. A tile's rows are solved as soon as they are held, under the
    //: next tile's steps; the pass after the run's last tile solves the last rows. One body serves every pass.
#pragma unroll 1
    for (unsigned g = 0;; ++g) {
      const bool tiled = pair < run.pairs;
      if (ops::lane_all(live)) rows(args, at, held, next, end);
      if (!tiled) break;
      const Place place = run.pair(args, pair);
      const auto& tile = args.layout.tile[c];
      ops::mbar_wait_suspended(ops::smem_addr(&accumulator.ready), g & 1);
      at = Token::of(args, place, warp, lane);
      live = block < place.live;
      if (ops::lane_all(live)) take(args, place, at, quarter, tile, c, held);
      //: Every lane must finish its tensor fence before lane zero releases the quarter.
      ops::warp_sync();
      ops::mbar_arrive_if(ops::smem_addr(&accumulator.released), lane == 0);
      next = tile.first_row;
      end = tile.first_row + tile.rows;
      if (++c == args.layout.tiles) {
        c = 0;
        ++pair;
      }
    }
    ops::device_fence();
  }
};

}  // namespace fsla::produce_prefill::blackwell
