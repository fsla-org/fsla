// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The decode form's CTA: a supply lane, three projector warps and a solver warp a sequence, slots of row sums between them
// (docs/specs/kernels/producer/blackwell.md#the-decode-form, docs/guides/blackwell/producer.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/address.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/mma.cuh"
#include "common/atoms/registers.cuh"
#include "common/atoms/warp.cuh"
#include "common/select.cuh"
#include "produce/blackwell/decode.cuh"
#include "produce/blackwell/decode_cursor.cuh"
#include "produce/blackwell/solve.cuh"

namespace fsla::produce::blackwell {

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
          ops::pack_byte4(__float_as_uint(fmaf(y[kAt], kDigits, kRound)),
                          __float_as_uint(fmaf(y[kAt + 1], kDigits, kRound)),
                          __float_as_uint(fmaf(y[kAt + 2], kDigits, kRound)),
                          __float_as_uint(fmaf(y[kAt + 3], kDigits, kRound)), kByteOfEach);
    });

    //: The row's planes: its token's line of each block, eight digits a lane. A decode call writes no other line.
    const auto& level = args.level[unit.level];
    const int blocks = args.aligned[unit.level] / F::kBlockDigits;
    //: FIXED by a tile's bytes in the 8-byte words a lane stores: the index is formed in words, which the launch bounds.
    const unsigned tile = F::kTileTokens * F::kLineBytes / 8;
#pragma unroll 1
    for (int output = 0; output < unit.outputs; ++output) {
      const int side = unit.side[output];
      const unsigned index =
          plane(args, sequence, place.head, side) * static_cast<unsigned>(blocks);
      auto* rows = level.digits[side != 0];
      ops::store_global_u64_if(ops::gather_wide(rows, (index + lane / 2) * tile + lane % 2, 8u),
                               uint2{digits[0], digits[1]}, lane < 2 * blocks);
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

//: @region entry
//: The decode CTA: the supply stages its units' operands ahead, the projectors step each stage as it lands, and a
//: unit's solve runs under the next unit's projection. `stamps` is the warp's cursor at the arm's stamp level, opened
//: at the kernel's entry: a tile's first units are stamped, a role's phases and its waits at the two hand-offs.
template <class Bt, int Stamp>
__device__ __forceinline__ void decode_cta(const DecodeArguments& args, int thread, unsigned block,
                                           DecodeCursor<Stamp>& stamps) {
  using F = DecodeForm;
  using S = DecodeStorage<Bt>;
  using T = DecodeStamps;
  const int warp = ops::warp_uniform(thread / F::kLanes);
  const int lane = thread % F::kLanes;
  stamps.stamp(warpline::kPhaseBegin, T::kEntry);
  const DecodePlace place = DecodePlace::of(args, block);
  auto& edges = *S::Tiles::template get<DecodeControls>();
  if (warp == F::kSupply) {
    if (lane < F::kMaxRing) {
      ops::mbar_init(ops::smem_addr(&edges.stage[lane].ready), 1);
      ops::mbar_init(ops::smem_addr(&edges.stage[lane].released), F::kProjectors);
    }
    ops::async_fence();
    ops::warp_sync();
    ops::rendezvous_arrive(DecodeEdge::kEntry, F::kThreads);
  } else {
    ops::rendezvous_group(DecodeEdge::kEntry, F::kThreads);
  }

  //: A unit's hand-off to the solvers is a named barrier: a waiting warp is parked, and issues nothing.
  int at = 0;
  bool reused = false;
  if (warp >= F::kFirstSolver) {
    constexpr int kRegisters = Stamp > 0 ? F::kStampedSolverRegisters : F::kSolverRegisters;
    ops::registers_down<kRegisters>();
    stamps.stamp(warpline::kPhaseBegin, T::kAwait);
#pragma unroll 1
    for (int i = 0; i < place.units; ++i) {
      const auto& unit = args.unit[place.first + i];
      const bool marked = i < T::kUnits;
      stamps.stamp(warpline::kWaitBegin, T::kSums, marked);
      ops::rendezvous_group(DecodeEdge::ready(at), F::kHandoffThreads);
      stamps.waited(marked);
      stamps.stamp(warpline::kWaitEnd, T::kSums, marked);
      stamps.stamp(warpline::kPhaseBegin, T::kSolve, marked);
      DecodeSolve<Bt>::run(args, unit, place, S::slot(args, at), DecodeEdge::released(at),
                           warp - F::kFirstSolver, lane);
      stamps.stamp(warpline::kPhaseBegin, T::kAwait, marked);
      at = at + 1 == F::kSlots ? 0 : at + 1;
    }
  } else {
    DecodeRing ring;
    bool leader = false;
    int primed = 0;
    //: Before the first warpgroup takes its registers, supply can issue up to one ring of copies.
    //: Waiting for a release here would depend on projectors still waiting at the grant.
    if (warp == F::kSupply) {
      leader = ops::elect_issuer();
      stamps.stamp(warpline::kPhaseBegin, T::kSupply);
      primed = args.copies < args.ring ? args.copies : args.ring;
      DecodeSupply<Bt>::issue(args, edges, args.unit[place.first], place, 0, 0, primed, leader,
                              ring, stamps, true);
    }
    ops::registers_up<F::kProjectorRegisters>();
    if (warp == F::kSupply) {
#pragma unroll 1
      for (int i = 0; i < place.units; ++i) {
        const auto& unit = args.unit[place.first + i];
#pragma unroll 1
        for (int pass = 0; pass < unit.passes; ++pass) {
          DecodeSupply<Bt>::issue(args, edges, unit, place, pass, primed, args.copies, leader, ring,
                                  stamps, i < T::kUnits);
          primed = 0;
        }
      }
    } else {
#pragma unroll 1
      for (int i = 0; i < place.units; ++i) {
        const bool marked = i < T::kUnits;
        //: A slot's next unit waits for the solvers of the unit before it there.
        if (reused) ops::rendezvous_group(DecodeEdge::released(at), F::kHandoffThreads);
        stamps.stamp(warpline::kPhaseBegin, T::kProject, marked);
        DecodeProject<Bt>::run(args, edges, args.unit[place.first + i], S::slot(args, at),
                               place.head, warp, lane, args.batch - place.sequence > F::kOctet,
                               ring, stamps, marked);
        ops::publish_fence();
        ops::rendezvous_arrive(DecodeEdge::ready(at), F::kHandoffThreads);
        stamps.stamp(warpline::kArrive, T::kSums, marked);
        stamps.stamp(warpline::kPhaseBegin, T::kAwait, marked);
        at = at + 1 == F::kSlots ? 0 : at + 1;
        reused = reused || at == 0;
      }
    }
  }
  stamps.close();
}

}  // namespace fsla::produce::blackwell
