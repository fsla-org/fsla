// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A solver warp's tiles: the hand-over of its lane quarter and the paced solve of the rows it holds
// (docs/guides/blackwell/producer.md).
#pragma once

#include <cuda_runtime.h>

#include "common/atoms/barrier.cuh"
#include "common/atoms/tensor.cuh"
#include "produce/blackwell/solve.cuh"

namespace fsla::produce::blackwell {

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
                                 __float_as_uint(value), at.live && kSlot < count);
      }
    });
  }

  //: @region handover
  //: A finished accumulator's lane quarter: the rows left in it and the values swept where they are, then the held
  //: rows' loads, which free it.
  __device__ __forceinline__ static void take(const Arguments& args, const Place& place,
                                              const Token& at, ops::TensorAddress quarter,
                                              const plan::ProduceTile& tile, bool first,
                                              Held& held) {
    ops::after_tensor_handoff();
    if (first && args.layout.gains != 0) gains(args, place, at, quarter, held);
    const int end = tile.first_row + tile.rows;
#pragma unroll 1
    for (int r = tile.first_row; r < end; ++r) {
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
#pragma unroll 1
    for (int r = tile.first_row; r < end; ++r) {
      const auto& row = args.layout.row[r];
      const int last = Layout::chunks(row.width) - 1;
      const int valid = row.width - last * kChunk;
      if (row.slot == Layout::kInPlace || valid == kChunk) continue;
      segment_of<Layout::kChunks>(
          row.slot + last, [&](auto m) { mask_tail(held.chunk[decltype(m)::value], valid); });
    }
    ops::before_tensor_handoff();
  }

  //: @region share
  //: Up to `budget` of the rows a thread holds, each solved and stored.
  __device__ __forceinline__ static int share(const Arguments& args, const Token& at, Held& held,
                                              int next, int end, int budget) {
#pragma unroll 1
    for (; next < end && budget > 0; ++next) {
      const auto& row = args.layout.row[next];
      if (row.slot == Layout::kInPlace) continue;
      Row<Residues>::run(args, Job::of(args, next), at, held, InRegisters{held, row.slot});
      --budget;
    }
    return next;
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
    int next = 0, end = 0, budget = 0, spare = 0, credit = 0, pair = 0, c = 0;
    unsigned pace = 0;
    //: `g` counts the run's tiles, pair after pair. The pass after the run's last tile solves the rows the thread
    //: still holds, with no pace to wait for: one body serves it and every tile.
#pragma unroll 1
    for (unsigned g = 0;; ++g) {
      const bool tiled = pair < run.pairs;
      const int stages = tiled ? args.stages : 1;
#pragma unroll 1
      for (int s = 0; s < stages; ++s) {
        auto& beat = edges.pace[pace % kPaces];
        if (tiled) ops::mbar_wait_suspended(ops::smem_addr(&beat.ready), (pace >> kPaceShift) & 1);
        //: The pace is released once it is seen, before its share: the issuer never waits on a row's solve.
        ops::mbar_arrive_if(ops::smem_addr(&beat.released), tiled && lane == 0);
        credit += spare;
        const bool carried = credit >= args.spread;
        credit -= carried ? args.spread : 0;
        const int rows = s == stages - 1 ? Layout::kMaxRows : budget + (carried ? 1 : 0);
        if (ops::lane_all(live)) next = share(args, at, held, next, end, rows);
        ++pace;
      }
      if (!tiled) break;
      const Place place = run.pair(args, pair);
      const auto& tile = args.layout.tile[c];
      ops::mbar_wait_suspended(ops::smem_addr(&accumulator.ready), g & 1);
      at = Token::of(args, place, warp, lane);
      live = block < place.live;
      if (ops::lane_all(live)) take(args, place, at, quarter, tile, c == 0, held);
      ops::mbar_arrive_if(ops::smem_addr(&accumulator.released), lane == 0);
      next = tile.first_row;
      end = tile.first_row + tile.rows;
      budget = args.share[c];
      spare = args.spare[c];
      credit = args.spread - 1;
      if (++c == args.layout.tiles) {
        c = 0;
        ++pair;
      }
    }
    ops::device_fence();
  }
};

}  // namespace fsla::produce::blackwell
