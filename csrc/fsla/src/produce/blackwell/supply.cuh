// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The supply lane's copies and the bias lines its warp writes (docs/guides/blackwell/producer.md).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"
#include "common/static_for.cuh"
#include "produce/blackwell/place.cuh"
#include "produce/blackwell/storage.cuh"

namespace fsla::produce::blackwell {

template <class Bt>
struct Supply {
  using S = Storage<Bt>;
  //: FIXED by a warp's 32 lanes writing a tile's 256 lines.
  static constexpr int kLaneLines = Layout::kTileColumns / ops::kBallotLanes;

  //: @region supply_bias
  //: A lane's lines of a tile: each column's FP32 bias as three BF16 pieces that sum to it exactly, the line's first
  //: three elements; zeros after them and where the column takes none.
  __device__ __forceinline__ static void bias_lines(const Arguments& args,
                                                    const plan::ProduceTile& tile, int head,
                                                    ops::SmemAddr lines, int lane) {
    unsigned first = 0, columns = 0, source = 0;
#pragma unroll 1
    for (int k = 0; k < tile.runs; ++k) {
      if (tile.run[k].biased) {
        first = tile.run[k].line;
        columns = tile.run[k].columns;
        source = tile.run[k].source;
      }
    }
    const auto* bias =
        reinterpret_cast<const unsigned*>(args.route_bias) + head * args.routing_columns + source;
    unsigned value[kLaneLines] = {};
    if (args.route_bias != nullptr && columns != 0) {
      static_for<kLaneLines>([&](auto k) {
        const unsigned at = lane * kLaneLines + decltype(k)::value - first;
        value[decltype(k)::value] = ops::load_global_u32(bias + (at < columns ? at : 0u));
      });
    }

    //: FIXED by a BF16 element's 16 bits of a packed pair.
    constexpr unsigned kElement = 0xffffu, kElementBits = 16;
    static_for<kLaneLines>([&](auto k) {
      const unsigned column = lane * kLaneLines + decltype(k)::value;
      const float whole =
          column - first < columns ? __uint_as_float(value[decltype(k)::value]) : 0.0f;
      const unsigned high = ops::pack_bf16x2(whole, 0.0f) & kElement;
      const float rest = whole - ops::bf16_bits_to_float(static_cast<unsigned short>(high));
      const unsigned middle = ops::pack_bf16x2(rest, 0.0f) & kElement;
      const float last = rest - ops::bf16_bits_to_float(static_cast<unsigned short>(middle));
      const unsigned low = ops::pack_bf16x2(last, 0.0f) & kElement;
      ops::store_shared_vec16(lines + column * S::kLine,
                              uint4{high | (middle << kElementBits), low, 0u, 0u});
    });
  }

  //: @region supply_slot
  //: A slot's copies: each live block's slice of the hidden states, then each run of the tile's weights in boxes of
  //: 8 << k lines.
  __device__ __forceinline__ static void slot(const Arguments& args, const plan::ProduceTile& tile,
                                              const Place& at, ops::SmemAddr slot,
                                              ops::SmemAddr full, int stage, bool leader) {
    const int k = stage * Layout::kStageK;
    unsigned bytes = at.live * S::kBlockBytes;
#pragma unroll 1
    for (int r = 0; r < tile.runs; ++r)
      bytes += Layout::rounded(tile.run[r].columns) * Layout::kLineBytes;
    ops::mbar_expect_bytes_if(full, ops::ByteCount{bytes}, leader);
#pragma unroll 1
    for (int b = 0; b < at.live; ++b)
      ops::stage_box_3d_if(slot + b * S::kBlockBytes, &args.maps.hidden, k,
                           at.token + b * Layout::kBlockTokens, at.batch, full, leader);
    const ops::SmemAddr weights = slot + args.blocks * S::kBlockBytes;
#pragma unroll 1
    for (int r = 0; r < tile.runs; ++r) {
      const auto& run = tile.run[r];
      const unsigned eights = Layout::rounded(run.columns) / Layout::kColumnGranule;
      unsigned line = run.line, column = run.source;
      static_for<kBoxes>([&](auto box) {
        constexpr unsigned kLines = Layout::kColumnGranule << decltype(box)::value;
        const bool live = (eights >> decltype(box)::value) & 1u;
        ops::stage_box_3d_if(weights + line * Layout::kLineBytes,
                             &args.maps.weights[run.tensor][decltype(box)::value], k, column,
                             at.head, full, leader && live);
        line += live ? kLines : 0u;
        column += live ? kLines : 0u;
      });
    }
  }

  //: @region supply
  __device__ __forceinline__ static void run(const Arguments& args, ControlBlock& edges,
                                             OperandBlock& operands, const Place& at, int lane) {
    const bool leader = ops::elect_issuer();
    const ops::SmemAddr stages = S::stages();
    const unsigned slot_bytes = args.layout.slot_bytes(args.blocks);
    unsigned index = 0, lap = 0;
#pragma unroll 1
    for (int c = 0; c < args.layout.tiles; ++c) {
      const auto& tile = args.layout.tile[c];
      auto& lines = edges.bias[c & 1];
      if (c >= 2) ops::mbar_wait_suspended(ops::smem_addr(&lines.released), ((c >> 1) - 1) & 1);
      bias_lines(args, tile, at.head, ops::smem_addr(operands.bias[c & 1]), lane);
      ops::async_fence();
      ops::warp_sync();
      ops::mbar_arrive_if(ops::smem_addr(&lines.ready), leader);
#pragma unroll 1
      for (int s = 0; s < args.stages; ++s) {
        auto& slot_edges = edges.slot[index];
        if (lap) ops::mbar_wait_suspended(ops::smem_addr(&slot_edges.released), (lap - 1) & 1);
        slot(args, tile, at, stages + index * slot_bytes, ops::smem_addr(&slot_edges.ready), s,
             leader);
        if (++index == static_cast<unsigned>(args.ring)) {
          index = 0;
          ++lap;
        }
      }
    }
  }
};

}  // namespace fsla::produce::blackwell
