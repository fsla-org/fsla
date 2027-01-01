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
#include "produce_prefill/blackwell/place.cuh"
#include "produce_prefill/blackwell/storage.cuh"

namespace fsla::produce_prefill::blackwell {

template <class Bt>
struct Supply {
  using S = Storage<Bt>;
  //: FIXED by a warp's 32 lanes writing a tile's 256 lines.
  static constexpr int kLaneLines = Layout::kTileColumns / ops::kBallotLanes;

  //: @region supply_bias
  //: A lane's lines of a tile: each column's centered bias as three BF16 pieces, the line's first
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
    unsigned value[kLaneLines] = {};
    if (args.route_bias != nullptr && columns != 0) {
      const auto offset = static_cast<std::size_t>(head) * args.routing_columns + source;
      const auto* bias = reinterpret_cast<const unsigned*>(args.route_bias) + offset;
      static_for<kLaneLines>([&](auto k) {
        const unsigned at = lane * kLaneLines + decltype(k)::value - first;
        value[decltype(k)::value] = ops::load_global_u32(bias + (at < columns ? at : 0u));
      });
      //: A lane's eight columns can straddle several logical rows. Reduce and shift each row
      //: separately, excluding gain columns, values and the tile's padding.
#pragma unroll 1
      for (int r = tile.first_row; r < tile.first_row + tile.rows; ++r) {
        const auto& row = args.layout.row[r];
        float top = -INFINITY;
        static_for<kLaneLines>([&](auto k) {
          constexpr int i = decltype(k)::value;
          const unsigned at = lane * kLaneLines + i;
          if (at - row.column < row.width) top = fmaxf(top, __uint_as_float(value[i]));
        });
#pragma unroll
        for (int d = ops::kBallotLanes / 2; d > 0; d /= 2) top = fmaxf(top, ops::lane_xor(top, d));
        static_for<kLaneLines>([&](auto k) {
          constexpr int i = decltype(k)::value;
          const unsigned at = lane * kLaneLines + i;
          if (at - row.column < row.width)
            value[i] = __float_as_uint(__uint_as_float(value[i]) - top);
        });
      }
    }

    //: FIXED by a BF16 element's 16 bits of a packed pair.
    constexpr unsigned kElement = 0xffffu, kElementBits = 16;
    constexpr unsigned kNegativeBf16Max = 0xff7fu;
    constexpr float kNegativeFp32Max = -0x1.fffffep127f;
    static_for<kLaneLines>([&](auto k) {
      const unsigned column = lane * kLaneLines + decltype(k)::value;
      const float whole = column - first < columns
                              ? fmaxf(__uint_as_float(value[decltype(k)::value]), kNegativeFp32Max)
                              : 0.0f;
      const unsigned rounded = ops::pack_bf16x2(whole, 0.0f) & kElement;
      const bool saturated = rounded > kNegativeBf16Max;
      const unsigned high = saturated ? kNegativeBf16Max : rounded;
      const float rest = whole - ops::bf16_bits_to_float(static_cast<unsigned short>(high));
      //: When the leading round saturates, truncate the middle piece.
      //: Otherwise the first two pieces can already total -2^128.
      const unsigned middle = saturated ? __float_as_uint(rest) >> kElementBits
                                        : ops::pack_bf16x2(rest, 0.0f) & kElement;
      const float last = rest - ops::bf16_bits_to_float(static_cast<unsigned short>(middle));
      const unsigned low = ops::pack_bf16x2(last, 0.0f) & kElement;
      ops::store_shared_vec16(lines + column * S::kLine,
                              uint4{high | (middle << kElementBits), low, 0u, 0u});
    });
  }

  //: @region supply_slot
  //: A slot's copies: each live block's slice of the hidden states, then each weight run largest box first,
  //: walking the launch list backwards.
  __device__ __forceinline__ static void slot(const Arguments& args, const plan::ProduceTile& tile,
                                              const Place& at, ops::SmemAddr slot,
                                              ops::SmemAddr full, int stage, unsigned bytes,
                                              bool leader) {
    const int k = stage * Layout::kStageK;
    ops::mbar_expect_bytes_if(full, ops::ByteCount{bytes}, leader);
    //: The box covers the allocated blocks. The map zero-fills any absent rows in the last pair.
    ops::stage_box_3d_if(slot, &args.maps.hidden, k, at.token, at.batch, full, leader);
    const ops::SmemAddr weights = slot + args.blocks * S::kBlockBytes;
    const CUtensorMap* maps = args.maps.weights;
#pragma unroll 1
    for (int c = tile.copies - 1; c >= 0; --c) {
      const unsigned word = tile.copy[c];
      ops::stage_box_3d_if(weights + (word & Layout::kCopyField) * Layout::kLineBytes,
                           maps + ((word >> Layout::kCopyMapShift) & Layout::kCopyField), k,
                           static_cast<int>(word >> Layout::kCopyColumnShift), at.head, full,
                           leader);
    }
  }

  //: @region supply
  __device__ __forceinline__ static void run(const Arguments& args, ControlBlock& edges,
                                             OperandBlock& operands, const Run& run, int lane) {
    const bool leader = ops::elect_issuer();
    const ops::SmemAddr stages = S::stages();
    const unsigned slot_bytes = args.layout.slot_bytes(args.blocks);
    //: `g` counts the run's tiles, pair after pair.
    unsigned g = 0;
    resource::Ring ring;
#pragma unroll 1
    for (int p = 0; p < run.pairs; ++p) {
      const Place at = run.pair(args, p);
#pragma unroll 1
      for (int c = 0; c < args.layout.tiles; ++c, ++g) {
        const auto& tile = args.layout.tile[c];
        auto& lines = edges.bias[BiasStages::stage(g)];
        if (g >= kBiasStages) lines.reserve(BiasStages::parity(g));
        //: A run stays on one head. With one or two tiles each buffer keeps its tile's lines
        //: across pairs. Without routing bias both buffers keep zeros.
        if (g < kBiasStages || (args.route_bias != nullptr && args.layout.tiles > kBiasStages))
          bias_lines(args, tile, at.head, ops::smem_addr(operands.bias[BiasStages::stage(g)]),
                     lane);
        ops::async_fence();
        ops::warp_sync();
        ops::mbar_arrive_if(ops::smem_addr(&lines.ready), leader);
        const unsigned bytes = args.blocks * S::kBlockBytes + tile.n * Layout::kLineBytes;
#pragma unroll 1
        for (int s = 0; s < args.stages; ++s) {
          auto& slot_edges = edges.slot[ring.stage()];
          if (ring.lap) slot_edges.reserve(ring.parity());
          slot(args, tile, at, stages + ring.stage() * slot_bytes,
               ops::smem_addr(&slot_edges.ready), s, bytes, leader);
          ring.advance(args.ring);
        }
      }
    }
  }
};

}  // namespace fsla::produce_prefill::blackwell
