// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Decode placement and the copy ring shared with the projector.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include "common/atoms/barrier.cuh"
#include "common/atoms/warp.cuh"
#include "common/static_for.cuh"
#include "produce_decode/blackwell/storage.cuh"
#include "common/atoms/copy.cuh"
#include "produce_decode/blackwell/decode_cursor.cuh"

namespace fsla::produce_decode::blackwell {

//: A CTA's sequences, write head and tile.
struct DecodePlace {
  int sequence, head, first, units;

  //: Each field is one value of the CTA, voted across the warp so that what branches on it is warp-uniform.
  __device__ static DecodePlace of(const DecodeArguments& args, unsigned block) {
    const unsigned rest = args.per_tiles.quotient(block);
    const int tile = ops::warp_uniform(static_cast<int>(block - rest * args.per_tiles.value));
    const unsigned group = args.per_heads.quotient(rest);
    return {ops::warp_uniform(static_cast<int>(group) * DecodeForm::kSequences),
            ops::warp_uniform(static_cast<int>(rest - group * args.per_heads.value)),
            args.first[tile], args.first[tile + 1] - args.first[tile]};
  }
};

//: The ring's copy a role is at, and the laps it has made: the supply and the projectors count the same copies.
struct DecodeRing {
  int at = 0;
  unsigned lap = 0;

  __device__ __forceinline__ void advance(const DecodeArguments& args) {
    at = at + 1 == args.ring ? 0 : at + 1;
    lap += at == 0;
  }
};

//: @region supply
template <class Bt>
struct DecodeSupply {
  using F = DecodeForm;
  using S = DecodeStorage<Bt>;

  //: A pass's copies in [begin, end). Only the first pass is split, at the register grant.
  template <class Stamps>
  __device__ __forceinline__ static void issue(const DecodeArguments& args,
                                               DecodeControlBlock& edges, const DecodeUnit& unit,
                                               const DecodePlace& place, int pass, int begin,
                                               int end, bool leader, DecodeRing& ring,
                                               Stamps& stamps, bool marked) {
    const CUtensorMap* states = &args.maps.states;
    const CUtensorMap* weights = args.maps.weights;
    const unsigned stride = static_cast<unsigned>(args.stride);
    const int first = pass * F::kPassOctets;
    const int left = unit.octets - first;
    const bool route = args.route_bytes != 0 && unit.kind != F::kValues && first < unit.logits;
    const bool gain = unit.gained && first + F::kPassOctets > unit.logits;
    const unsigned bias_bytes =
        static_cast<unsigned>((route ? args.route_bytes : 0) + (gain ? args.gain_bytes : 0));
    const unsigned lines = static_cast<unsigned>(
        F::kStateLines + (left < F::kPassOctets ? left : F::kPassOctets) * F::kOctet);
#pragma unroll 1
    for (int copy = begin; copy < end; ++copy) {
      const int c0 = copy * args.step[0], c1 = copy * args.step[1];
      auto& edge = edges.stage[ring.at];
      if (ring.lap != 0)
        ops::mbar_wait_suspended(ops::smem_addr(&edge.released), (ring.lap - 1) & 1u);
      const ops::SmemAddr base = S::stage(args, ring.at), full = ops::smem_addr(&edge.ready);
      stamps.stamp(warpline::kIssue, DecodeStamps::kCopies,
                   marked && pass == 0 && copy < DecodeStamps::kCopiesStamped);
      const unsigned bytes = lines * stride * Layout::kLineBytes + (copy == 0 ? bias_bytes : 0u);
      ops::mbar_expect_bytes_if(full, ops::ByteCount{bytes}, leader);
      ops::stage_box_4d_if(base, states, c0, c1, place.sequence, 0, full, leader);
#pragma unroll 1
      for (int c = 0; c < unit.copies[pass]; ++c) {
        const unsigned word = unit.copy[pass][c];
        ops::stage_box_4d_if(
            base + stride * (F::kStateLines + (word & Layout::kCopyField)) * Layout::kLineBytes,
            weights + ((word >> Layout::kCopyMapShift) & Layout::kCopyField), c0, c1,
            static_cast<int>(word >> Layout::kCopyColumnShift), place.head, full, leader);
      }
      //: The first copy alone carries the pass's bias boxes, including across the register grant.
      if (copy == 0 && bias_bytes != 0) {
        const auto dst = S::bias(args, ring.at);
        const int column =
            args.route_start + place.head * args.routing_columns + unit.source + first * F::kOctet;
        const int gains = args.gain_start + place.head * args.gain_columns;
        ops::stage_box_4d_if(dst, &args.maps.route_bias, column - column % F::kBiasGroup, 0, 0, 0,
                             full, leader && route);
        ops::stage_box_4d_if(dst + args.gain_offset, &args.maps.gain_bias,
                             gains - gains % F::kBiasGroup, 0, 0, 0, full, leader && gain);
      }
      ring.advance(args);
    }
  }
};

}  // namespace fsla::produce_decode::blackwell
