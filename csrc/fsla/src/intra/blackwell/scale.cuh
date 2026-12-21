// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A scale warp: the levels' scores in, a tile pair's weights out (docs/guides/blackwell/intra.md#a-scale-warps-order).
#pragma once

#include "common/atoms/copy.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/tensor.cuh"
#include "intra/blackwell/storage.cuh"
#include "intra/blackwell/walk.cuh"

namespace fsla::intra::blackwell {

//: A warp holds its lane quarter's 32 read tokens against one half of the write tile's 64 tokens.
template <class S, int Channels>
struct Scale {
  static constexpr int kHalf = Layout::kWriteTile / 2;
  static constexpr int kQuads = kHalf / 4;
  static constexpr int kPairs = kHalf / 2;

  Handoffs& edges;
  const Arguments& args;
  const Walk& walk;
  int quarter, half, lane;
  bool lead;

  //: A score tile's words for this warp's half of the write tile, issued and not yet waited on.
  __device__ __forceinline__ ops::TensorWords32 scores(unsigned tile) const {
    const unsigned column = Layout{Channels}.score(tile) + half * kHalf;
    return ops::read_tensor_words(
        own_column(edges.tensor_base, static_cast<unsigned>(quarter * ops::kBallotLanes), column));
  }

  //: A pair of levels' commit: after it the two tiles' loads are issued together.
  __device__ __forceinline__ void taken(unsigned pair) const {
    Turn{pair}.wait(ready(edges, Handoffs::kScore));
    ops::after_tensor_handoff();
  }

  //: Both tiles go back once the registers hold the pair's scores.
  __device__ __forceinline__ void given(unsigned& pair) const {
    ops::tensor_reads_done();
    ops::before_tensor_handoff();
    arrive(released(edges, Handoffs::kScore), lead);
    ++pair;
  }

  //: The pair's two levels multiply; at depth three and four the second pair's product multiplies the first's.
  __device__ __forceinline__ void term(float (&weight)[kHalf], unsigned& pair) const {
    float other[kHalf];
    taken(pair);
    const auto first = scores(0);
    if (args.levels > 1) {
      const auto second = scores(1);
      given(pair);
#pragma unroll
      for (int i = 0; i < kHalf; ++i)
        weight[i] = static_cast<float>(static_cast<int>(first.values[i]))
                    * static_cast<float>(static_cast<int>(second.values[i]));
    } else {
      given(pair);
#pragma unroll
      for (int i = 0; i < kHalf; ++i)
        weight[i] = static_cast<float>(static_cast<int>(first.values[i]));
    }
    if (args.levels > 2) {
      taken(pair);
      const auto third = scores(0);
      if (args.levels > 3) {
        const auto fourth = scores(1);
        given(pair);
#pragma unroll
        for (int i = 0; i < kHalf; ++i)
          other[i] = static_cast<float>(static_cast<int>(third.values[i]))
                     * static_cast<float>(static_cast<int>(fourth.values[i]));
      } else {
        given(pair);
#pragma unroll
        for (int i = 0; i < kHalf; ++i)
          other[i] = static_cast<float>(static_cast<int>(third.values[i]));
      }
#pragma unroll
      for (int i = 0; i < kHalf; ++i) weight[i] *= other[i];
    }
  }

  //: At a stored width that fills half a slice the mass columns lie in the last slice's own lines, where the
  //: copy landed zeros: a lane a token line writes their ones, at the swizzled place of the line's fifth chunk.
  __device__ __forceinline__ void mass(ops::SmemAddr stage) const {
    if constexpr (Channels % Layout::kSliceChannels != 0) {
      constexpr unsigned kOne = 0x3F803F80u;
      constexpr unsigned kChunk = Channels % Layout::kSliceChannels / Layout::kMass;
      const unsigned line = (quarter % 2) * ops::kBallotLanes + lane;
      const ops::SmemAddr last =
          stage + (Layout{Channels}.value_slices() - 1) * Layout::kSliceBytes;
      const unsigned chunk = kChunk ^ (line % Layout::kCoreLines);
      if (half == 0 && quarter < 2)
        ops::store_shared_vec16(last + line * Layout::kLineBytes + chunk * S::kLineBytes,
                                uint4{kOne, kOne, kOne, kOne});
      ops::async_fence();
      ops::warp_sync();
    }
  }

  __device__ __forceinline__ void run() const {
    const auto& fit = args.fit;
    const int plane = (walk.batch * args.heads + walk.head) * args.read_terms;
    unsigned pair = 0;
    Ring values{};
    walk.each(fit, args.read_terms, [&](const Visit& at) {
      //: a read token past the window's tokens takes its tile's row a tile back: loaded, never reduced
      const int token = at.read * Layout::kReadBlock + quarter * ops::kBallotLanes + lane;
      const int row = walk.token + (token < walk.held ? token : token - Layout::kWriteTile);
      float sum[kHalf];
#pragma unroll 1
      for (int n = 0; n < at.in_hand; ++n) {
        //: issued ahead of the term's commits, used after its last level
        const float factor =
            args.read_factor[(plane + at.term + n) * args.tokens + row] * args.unit;
        float weight[kHalf];
        term(weight, pair);
        if (n == 0) {
#pragma unroll
          for (int i = 0; i < kHalf; ++i) sum[i] = weight[i] * factor;
        } else {
#pragma unroll
          for (int i = 0; i < kHalf; ++i) sum[i] += weight[i] * factor;
        }
      }

      //: the write factors ride the values stage
      Turn{values.lap}.wait(ready(edges, Handoffs::kValues + values.index));
      mass(S::values(values.index));
      const ops::SmemAddr factors =
          S::values(values.index) + Layout{Channels}.factors() + half * kHalf * sizeof(float);
      values.advance(fit.depth);
      uint4 write[kQuads];
#pragma unroll
      for (int i = 0; i < kQuads; ++i)
        write[i] = ops::load_shared_vec16(factors + i * sizeof(uint4));
#pragma unroll
      for (int i = 0; i < kQuads; ++i) {
        sum[4 * i] *= __uint_as_float(write[i].x);
        sum[4 * i + 1] *= __uint_as_float(write[i].y);
        sum[4 * i + 2] *= __uint_as_float(write[i].z);
        sum[4 * i + 3] *= __uint_as_float(write[i].w);
      }
      //: only the read block's own two write tiles hold a write token later than a read token
      if (at.tile >= 2 * at.read) {
        const int reach = token - (at.tile * Layout::kWriteTile + half * kHalf);
#pragma unroll
        for (int i = 0; i < kHalf; ++i) sum[i] = i <= reach ? sum[i] : 0.f;
      }
      ops::TensorWords16 packed;
#pragma unroll
      for (int i = 0; i < kPairs; ++i)
        packed.values[i] = ops::pack_bf16x2(sum[2 * i], sum[2 * i + 1]);

      const unsigned set = Handoffs::kWeights + (at.index & 1u);
      const unsigned column = Layout{Channels}.weights(at.index & 1u) + half * kHalf / 2;
      Turn{at.index >> 1}.acquire(released(edges, set));
      ops::after_tensor_handoff();
      ops::write_tensor_words(
          own_column(edges.tensor_base, static_cast<unsigned>(quarter * ops::kBallotLanes), column),
          packed);
      ops::tensor_writes_done();
      ops::before_tensor_handoff();
      arrive(ready(edges, set), lead);
    });
  }
};

}  // namespace fsla::intra::blackwell
