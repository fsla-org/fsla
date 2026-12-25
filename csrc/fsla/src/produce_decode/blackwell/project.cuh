// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Register projection of a pass of octets.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include "common/atoms/barrier.cuh"
#include "common/atoms/warp.cuh"
#include "common/static_for.cuh"
#include "produce_decode/blackwell/storage.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/mma.cuh"
#include "produce_decode/blackwell/supply.cuh"

namespace fsla::produce_decode::blackwell {

//: @region project
template <class Bt>
struct DecodeProject {
  using F = DecodeForm;
  using S = DecodeStorage<Bt>;

  //: An octet's chains of steps in a warp of `count` octets: four chains a warp keep the tensor pipe full.
  static constexpr int chains(int count) { return count == 1 ? 4 : count == 4 ? 1 : 2; }

  //: A stage's operands as a lane holds them: its two 16-byte chunks of its two sequences' hidden states and of
  //: each of its octets' columns.
  template <int Count>
  struct Operands {
    uint4 state[4];
    uint4 weights[Count][2];
  };

  //: Lane (g, t) holds sequences g and g + 8 and each octet's column g. A load is served eight lanes at a time, two
  //: rows' four pieces: a row's line of a stage is `stride` lines a row on, and a stride 4 past a multiple of 8 puts
  //: the two rows' pieces in different halves of a line, eight places. `high` is whether the group has a sequence
  //: past its eighth.
  template <int Count>
  __device__ __forceinline__ static Operands<Count> load(ops::SmemAddr base, unsigned stride,
                                                         int stage, int first, int lane,
                                                         bool high) {
    const unsigned row = static_cast<unsigned>(lane / 4), piece = static_cast<unsigned>(lane % 4);
    const unsigned line = stride * row + static_cast<unsigned>(stage);
    //: FIXED by the 128-byte swizzle: a line's 16-byte chunk c lies at chunk c XOR the line's index modulo 8.
    const unsigned key = line % F::kOctet;
    const unsigned near = (piece ^ key) * sizeof(uint4), far = ((4u + piece) ^ key) * sizeof(uint4);
    const unsigned octet = stride * F::kOctet * Layout::kLineBytes;
    const ops::SmemAddr low = base + line * Layout::kLineBytes;
    Operands<Count> out;
    out.state[0] = ops::load_shared_v4(low + near);
    out.state[2] = ops::load_shared_v4(low + far);
    out.state[1] = out.state[3] = uint4{};
    if (high) {
      out.state[1] = ops::load_shared_v4(low + octet + near);
      out.state[3] = ops::load_shared_v4(low + octet + far);
    }
    static_for<Count>([&](auto i) {
      constexpr int kAt = decltype(i)::value;
      const ops::SmemAddr at =
          low
          + static_cast<unsigned>(F::kStateLines / F::kOctet + first + F::kProjectors * kAt)
                * octet;
      out.weights[kAt][0] = ops::load_shared_v4(at + near);
      out.weights[kAt][1] = ops::load_shared_v4(at + far);
    });
    return out;
  }

  //: A stage's four steps an octet, each into the chain of its position.
  template <int Count, int Chains>
  __device__ __forceinline__ static void steps(const Operands<Count>& in,
                                               float (&sums)[Count][Chains][4]) {
    static_for<F::kSteps>([&](auto s) {
      constexpr int kStep = decltype(s)::value, kHalf = kStep / 2;
      const uint4& a = in.state[2 * kHalf];
      const uint4& b = in.state[2 * kHalf + 1];
      static_for<Count>([&](auto i) {
        constexpr int kAt = decltype(i)::value;
        const uint4& w = in.weights[kAt][kHalf];
        if constexpr (kStep % 2 == 0) {
          ops::register_mma(sums[kAt][kStep % Chains], uint4{a.x, a.y, b.x, b.y}, uint2{w.x, w.y});
        } else {
          ops::register_mma(sums[kAt][kStep % Chains], uint4{a.z, a.w, b.z, b.w}, uint2{w.z, w.w});
        }
      });
    });
  }

  //: A pass of a warp's `Count` octets: each copy's stages as it lands, two sets of operands in turn, each loaded while
  //: the other is stepped, then the octets' sums into the unit's slot.
  template <int Count, class Stamps>
  __device__ __forceinline__ static void pass(const DecodeArguments& args,
                                              DecodeControlBlock& edges, ops::SmemAddr slot,
                                              const DecodeUnit& unit, int head, int octet,
                                              int first, int lane, bool high, float origin,
                                              DecodeRing& ring, Stamps& stamps, bool marked) {
    if constexpr (Count == 0) {
#pragma unroll 1
      for (int copy = 0; copy < args.copies; ++copy) {
        auto& edge = edges.stage[ring.at];
        stamps.stamp(warpline::kWaitBegin, DecodeStamps::kCopy,
                     marked && copy < DecodeStamps::kCopiesStamped);
        ops::mbar_wait_suspended(ops::smem_addr(&edge.ready), ring.lap & 1u);
        stamps.stamp(warpline::kWaitEnd, DecodeStamps::kCopy,
                     marked && copy < DecodeStamps::kCopiesStamped);
        ops::mbar_arrive_if(ops::smem_addr(&edge.released), lane == 0);
        ring.advance(args);
      }
    } else {
      constexpr int kChains = chains(Count);
      float sums[Count][kChains][4] = {};
      uint2 bias[Count] = {};
      const unsigned stride = static_cast<unsigned>(args.stride);
      int left = args.stages;
#pragma unroll 1
      for (int copy = 0; copy < args.copies; ++copy) {
        auto& edge = edges.stage[ring.at];
        stamps.stamp(warpline::kWaitBegin, DecodeStamps::kCopy,
                     marked && copy < DecodeStamps::kCopiesStamped);
        ops::mbar_wait_suspended(ops::smem_addr(&edge.ready), ring.lap & 1u);
        stamps.stamp(warpline::kWaitEnd, DecodeStamps::kCopy,
                     marked && copy < DecodeStamps::kCopiesStamped);
        const ops::SmemAddr base = S::stage(args, ring.at);
        const int live = left < args.stride ? left : args.stride;
        //: Each lane holds the same column pair for its two sequences. Read both shifts before
        //: releasing the first copy, then add them after reducing the chains in their original order.
        if (copy == 0 && unit.kind != F::kValues) {
          const auto box = S::bias(args, ring.at);
          const int route =
              (args.route_start + head * args.routing_columns + unit.source) % F::kBiasGroup;
          const int gains = (args.gain_start + head * args.gain_columns) % F::kBiasGroup;
          static_for<Count>([&](auto i) {
            constexpr int kAt = decltype(i)::value;
            const int local = first + F::kProjectors * kAt;
            const int gain = octet + local - unit.logits;
            const int offset =
                (gain >= 0 ? gains + gain * F::kOctet : route + local * F::kOctet) + (lane % 4) * 2;
            const auto at = box + (gain >= 0 ? args.gain_offset : 0) + offset * sizeof(float);
            const bool live = gain >= 0 || args.route_bytes != 0;
            bias[kAt].x = ops::load_shared_u32_if(at, live);
            bias[kAt].y = ops::load_shared_u32_if(at + sizeof(float), live);
          });
        }
        //: The even stage is ready on entry. Load each next stage before stepping its predecessor, then
        //: consume the last pair or single stage without reading another copy of either operand set.
        Operands<Count> even = load<Count>(base, stride, 0, first, lane, high);
        int stage = 0;
#pragma unroll 1
        for (; stage + 2 < live; stage += 2) {
          const auto odd = load<Count>(base, stride, stage + 1, first, lane, high);
          steps<Count, kChains>(even, sums);
          even = load<Count>(base, stride, stage + 2, first, lane, high);
          steps<Count, kChains>(odd, sums);
        }
        if (stage + 1 < live) {
          const auto odd = load<Count>(base, stride, stage + 1, first, lane, high);
          steps<Count, kChains>(even, sums);
          even = odd;
        }
        steps<Count, kChains>(even, sums);
        //: All lanes finish their shared reads before lane zero lets the next tensor copy reuse the slot.
        ops::async_fence();
        ops::warp_sync();
        ops::mbar_arrive_if(ops::smem_addr(&edge.released), lane == 0);
        left -= live;
        ring.advance(args);
      }

      static_for<Count>([&](auto i) {
        constexpr int kAt = decltype(i)::value;
        float total[4];
        static_for<4>([&](auto r) {
          constexpr int kOf = decltype(r)::value;
          total[kOf] = sums[kAt][0][kOf];
          static_for<kChains - 1>(
              [&](auto c) { total[kOf] += sums[kAt][decltype(c)::value + 1][kOf]; });
        });
        if (unit.kind != F::kValues) {
          const float shift = octet + first + F::kProjectors * kAt < unit.logits ? origin : 0.0f;
          const float x = __uint_as_float(bias[kAt].x) - shift;
          const float y = __uint_as_float(bias[kAt].y) - shift;
          total[0] += x;
          total[1] += y;
          total[2] += x;
          total[3] += y;
        }
        //: A lane's sums of its column pair for the first eight sequences, then for the last eight.
        const ops::SmemAddr block =
            slot
            + static_cast<unsigned>((octet + first + F::kProjectors * kAt) * F::kBlockBytes
                                    + lane * 8);
        ops::store_shared_f32x2(block, total[0], total[1]);
        ops::store_shared_f32x2(block + F::kSumBytes / 2, total[2], total[3]);
      });
    }
  }

  //: A projector warp's passes of a unit: of a pass's twelve octets it takes every third from its own index.
  template <class Stamps>
  __device__ __forceinline__ static void run(const DecodeArguments& args, DecodeControlBlock& edges,
                                             const DecodeUnit& unit, ops::SmemAddr slot, int head,
                                             int warp, int lane, bool high, DecodeRing& ring,
                                             Stamps& stamps, bool marked) {
    //: A row may span several bias boxes. Each projector uses the same maximum across all its passes.
    float origin = 0.0f;
    if (args.route_bias != nullptr && unit.kind != F::kValues) {
      const auto* bias = reinterpret_cast<const unsigned*>(args.route_bias)
                         + head * args.routing_columns + unit.source;
      constexpr int kGroups = Layout::kTileColumns / F::kLanes;
      float part[kGroups];
      static_for<kGroups>([&](auto i) {
        constexpr int kAt = decltype(i)::value;
        const int column = kAt * F::kLanes + lane;
        const bool valid = column < unit.width;
        part[kAt] = __uint_as_float(ops::load_global_u32_if(bias + (valid ? column : 0), valid,
                                                            __float_as_uint(-INFINITY)));
      });
      origin = -INFINITY;
      static_for<kGroups>([&](auto i) { origin = fmaxf(origin, part[decltype(i)::value]); });
#pragma unroll
      for (int d = F::kLanes / 2; d > 0; d /= 2) origin = fmaxf(origin, ops::lane_xor(origin, d));
    }
#pragma unroll 1
    for (int index = 0; index < unit.passes; ++index) {
      const int octet = index * F::kPassOctets;
      const int left = unit.octets - octet - warp;
      const int mine = left <= 0 ? 0 : (left + F::kProjectors - 1) / F::kProjectors;
      if (mine >= 4) {
        pass<4>(args, edges, slot, unit, head, octet, warp, lane, high, origin, ring, stamps,
                marked && index == 0);
      } else if (mine == 3) {
        pass<3>(args, edges, slot, unit, head, octet, warp, lane, high, origin, ring, stamps,
                marked && index == 0);
      } else if (mine == 2) {
        pass<2>(args, edges, slot, unit, head, octet, warp, lane, high, origin, ring, stamps,
                marked && index == 0);
      } else if (mine == 1) {
        pass<1>(args, edges, slot, unit, head, octet, warp, lane, high, origin, ring, stamps,
                marked && index == 0);
      } else {
        pass<0>(args, edges, slot, unit, head, octet, warp, lane, high, origin, ring, stamps,
                marked && index == 0);
      }
    }
  }
};

}  // namespace fsla::produce_decode::blackwell
