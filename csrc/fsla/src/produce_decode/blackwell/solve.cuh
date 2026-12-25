// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Cooperative solve and compact row stores for one sequence.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include "common/atoms/barrier.cuh"
#include "common/atoms/warp.cuh"
#include "common/static_for.cuh"
#include "produce_decode/blackwell/storage.cuh"
#include "common/produce/solve.cuh"
#include "common/atoms/memory.cuh"
#include "produce_decode/blackwell/supply.cuh"

namespace fsla::produce_decode::blackwell {

using produce::kSweepCap;
using produce::kLog2e;
using produce::kDigits;
using produce::kByteOfEach;
using produce::rounded_digit;
using produce::softplus;

//: @region solve
template <class Bt>
struct DecodeSolve {
  using F = DecodeForm;

  //: An octet of a unit's sums for one sequence. A lane with no octet reads the unit's first and holds zeros.
  __device__ __forceinline__ static void join(ops::SmemAddr slot, int octet, int sequence,
                                              bool live, float* sums) {
    const ops::SmemAddr at =
        slot
        + static_cast<unsigned>((live ? octet : 0) * F::kBlockBytes
                                + sequence * F::kOctet * static_cast<int>(sizeof(float)));
    const uint4 low = ops::load_shared_v4(at);
    const uint4 high = ops::load_shared_v4(at + sizeof(uint4));
    const unsigned word[F::kOctet] = {low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w};
    static_for<F::kOctet>([&](auto k) {
      constexpr int kAt = decltype(k)::value;
      sums[kAt] = live ? __uint_as_float(word[kAt]) : 0.0f;
    });
  }

  //: `Count` values across the warp's lanes, by halving distances from the unit's reach.
  template <int Count, class Op>
  __device__ __forceinline__ static void across(const DecodeUnit& unit, float (&values)[Count],
                                                Op&& op) {
#pragma unroll 1
    for (int distance = unit.reach; distance > 0; distance >>= 1) {
      static_for<Count>([&](auto i) {
        constexpr int kAt = decltype(i)::value;
        values[kAt] = op(values[kAt], ops::lane_xor(values[kAt], distance));
      });
    }
  }

  //: A side's plane of a level for a sequence and head: the write's, or a read term's.
  __device__ __forceinline__ static unsigned plane(const DecodeArguments& args, int sequence,
                                                   int head, int side) {
    const unsigned at = static_cast<unsigned>(sequence * args.heads + head);
    return side == 0 ? at : at * args.terms + (side - 1);
  }

  //: The unit's value channels of one sequence: a lane's octet rounded to BF16 pairs and stored.
  __device__ __forceinline__ static void values(const DecodeArguments& args, const DecodeUnit& unit,
                                                const DecodePlace& place, int sequence, int lane,
                                                const float* sums) {
    const unsigned base = static_cast<unsigned>(sequence * args.heads + place.head) * args.channels;
    const unsigned row = base + unit.source + lane * F::kOctet;
    static_for<F::kOctet / 2>([&](auto p) {
      constexpr int kAt = decltype(p)::value;
      ops::store_global_u32_if(ops::gather_wide(args.values, row / 2 + kAt, sizeof(unsigned)),
                               ops::pack_bf16x2(sums[2 * kAt], sums[2 * kAt + 1]),
                               lane < unit.logits && lane * F::kOctet + 2 * kAt < unit.width);
    });
  }

  //: A row of one sequence: its solve across the lanes, an octet a lane, and its stores.
  __device__ __forceinline__ static void row(const DecodeArguments& args, const DecodeUnit& unit,
                                             const DecodePlace& place, int sequence, int lane,
                                             float* x, const float* gains) {
    const int width = unit.width;
    //: A logit past the row's width is absent: under every threshold, and nothing in an exponential's sum.
    static_for<F::kOctet>([&](auto k) {
      constexpr int kAt = decltype(k)::value;
      x[kAt] = lane * F::kOctet + kAt < width ? x[kAt] : -INFINITY;
    });
    float top[1] = {fmaxf(fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])),
                          fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7])))};
    across(unit, top, [](float a, float b) { return fmaxf(a, b); });

    //: Keep the sweep threshold close to zero even when every logit has a large common offset.
    static_for<F::kOctet>([&](auto k) { x[decltype(k)::value] -= top[0]; });
    float y[F::kOctet];
    float value = 0.0f;
    if (ops::lane_any(unit.kind == kSoftmax)) {
      float own[2] = {};
      static_for<F::kOctet>([&](auto k) {
        constexpr int kAt = decltype(k)::value;
        y[kAt] = ops::exp2_approx(x[kAt] * kLog2e);
        own[kAt % 2] += y[kAt];
      });
      float sum[1] = {own[0] + own[1]};
      across(unit, sum, [](float a, float b) { return a + b; });
      value = ops::rcp_approx(sum[0]);
    } else {
      const bool squared = unit.kind == kEntmax15;
      float threshold = -1.0f, held = 0.0f;
#pragma unroll 1
      for (int sweep = 0; sweep < kSweepCap; ++sweep) {
        const float cut = ops::opaque(threshold);
        float first[2] = {}, second[2] = {}, above[2] = {};
        static_for<F::kOctet>([&](auto k) {
          constexpr int kAt = decltype(k)::value;
          const float t = fmaxf(x[kAt] - cut, 0.0f);
          first[kAt % 2] += t;
          second[kAt % 2] = fmaf(t, t, second[kAt % 2]);
          above[kAt % 2] += t > 0.0f ? 1.0f : 0.0f;
        });
        float total[3] = {first[0] + first[1], second[0] + second[1], above[0] + above[1]};
        across(unit, total, [](float a, float b) { return a + b; });
        //: The row's count is its last sweep's: the set is the one its threshold was solved on, and exact.
        if (!ops::lane_any(total[2] != held)) break;
        held = total[2];
        //: The exact threshold of the logits above this one: entmax's from their squares' sum at 4, sparsemax's
        //: from their sum at 1.
        const float root =
            ops::sqrt_approx(fmaxf(fmaf(total[0], total[0], -total[2] * (total[1] - 4.0f)), 0.0f));
        const float step = squared ? total[0] - root : total[0] - 1.0f;
        threshold += step * ops::rcp_approx(total[2]);
      }
      const float reach = -threshold, unit_of = ops::rcp_approx(reach);
      static_for<F::kOctet>([&](auto k) {
        constexpr int kAt = decltype(k)::value;
        const float t = fmaxf(x[kAt] - threshold, 0.0f) * unit_of;
        y[kAt] = squared ? t * t : t;
      });
      value = squared ? 0.25f * reach * reach : reach;
    }

    //: A lane past the row's reach holds no part of its totals: its digits are the zeros of a logit past the width.
    static_for<F::kOctet>([&](auto k) {
      constexpr int kAt = decltype(k)::value;
      y[kAt] = lane * F::kOctet + kAt < width ? y[kAt] : 0.0f;
    });
    unsigned digits[2];
    static_for<2>([&](auto g) {
      constexpr int kAt = 4 * decltype(g)::value;
      digits[decltype(g)::value] =
          ops::pack_byte4(__float_as_uint(rounded_digit(y[kAt], kDigits)),
                          __float_as_uint(rounded_digit(y[kAt + 1], kDigits)),
                          __float_as_uint(rounded_digit(y[kAt + 2], kDigits)),
                          __float_as_uint(rounded_digit(y[kAt + 3], kDigits)), kByteOfEach);
    });

    //: A compact plane is one contiguous row. Each lane stores its octet, including aligned zeros.
    const auto& level = args.level[unit.level];
    const int octets = args.aligned[unit.level] / F::kOctet;
#pragma unroll 1
    for (int output = 0; output < unit.outputs; ++output) {
      const int side = unit.side[output];
      const unsigned index = plane(args, sequence, place.head, side) * octets + lane;
      auto* rows = level.digits[side != 0];
      ops::store_global_u64_if(ops::gather_wide(rows, index, sizeof(uint2)),
                               uint2{digits[0], digits[1]}, lane < octets);
    }
    //: Its scale in each plane, a first level's times its side's gain: the lane that holds a gain's slot forms it and
    //: stores that plane's scale, and the first lane the scale of a plane with no gain.
#pragma unroll 1
    for (int output = 0; output < unit.outputs; ++output) {
      const int side = unit.side[output], slot = unit.gain[output];
      const int held = slot < 0 ? 0 : slot;
      float logit = 0.0f;
      static_for<F::kOctet>([&](auto k) {
        constexpr int kAt = decltype(k)::value;
        logit = held % F::kOctet == kAt ? gains[kAt] : logit;
      });
      const float gain = slot >= 0 ? softplus(logit) : 1.0f;
      ops::store_global_u32_if(
          ops::gather_wide(level.scale[side != 0], plane(args, sequence, place.head, side),
                           sizeof(float)),
          __float_as_uint(value * gain), lane == held / F::kOctet);
    }
  }

  //: A solver warp's unit for its sequence: the sums taken out of the slot, which is then released, and the solve. A
  //: warp whose sequence the call does not have releases the slot and takes nothing.
  __device__ __forceinline__ static void run(const DecodeArguments& args, const DecodeUnit& unit,
                                             const DecodePlace& place, ops::SmemAddr slot,
                                             int released, int member, int lane) {
    const int sequence = place.sequence + member;
    //: What the warp branches on is voted, so the branch is the whole warp's.
    if (!ops::lane_any(sequence < args.batch)) {
      ops::rendezvous_arrive(released, F::kHandoffThreads);
      return;
    }
    float sums[F::kOctet], gains[F::kOctet];
    join(slot, lane, member, lane < unit.logits, sums);
    join(slot, unit.logits + lane, member, unit.logits + lane < unit.octets, gains);
    ops::rendezvous_arrive(released, F::kHandoffThreads);
    if (ops::lane_any(unit.kind == F::kValues)) {
      values(args, unit, place, sequence, lane, sums);
    } else {
      row(args, unit, place, sequence, lane, sums, gains);
    }
  }
};

}  // namespace fsla::produce_decode::blackwell
