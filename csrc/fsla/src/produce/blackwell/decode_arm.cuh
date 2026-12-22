// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The decode form's CTA: four projector warps and a solver warp a sequence, a ring of row sums between them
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

//: @region project
template <class Bt>
struct DecodeProject {
  using F = DecodeForm;

  //: A cell's operands of one chunk: a lane's hidden states of its two sequences and its column's weights.
  struct Operands {
    uint4 low, high, weights;
  };

  //: A cell: an octet's slice as one chain. Its three operand rows are the lane's own where the call has them and a
  //: row it does have where it has not (the group's first sequence, the head's first column): nobody reads those
  //: sums, and no load is under a condition. A row is its first element's index in its tensor.
  struct Cell {
    unsigned low, high, weights, first, sums;
    bool live;
  };

  __device__ __forceinline__ static Cell cell(const DecodeArguments& args, const DecodeUnit& unit,
                                              const DecodePlace& place, int index, int lane) {
    const bool live = index < unit.cells();
    const unsigned held = static_cast<unsigned>(live ? index : 0);
    const unsigned part = unit.wrap.quotient(held);
    const unsigned octet = held - part * unit.wrap.value;
    const int row = lane / 4, piece = lane % 4;
    const int at = static_cast<int>(octet) * F::kOctet + row;
    //: The lane's column: a value channel, a logit of the row, or the gain column of one of its outputs.
    const bool valued = unit.kind == F::kValues, logit = octet < unit.logits;
    const int output = at - unit.logits * F::kOctet;
    const bool gained = !valued && !logit && output < unit.outputs;
    const int slot = unit.gain[gained ? output : 0];
    const int own = at < unit.width ? unit.source + at : 0;
    const int column = gained            ? (slot >= 0 ? args.routing_columns + slot : 0)
                       : logit || valued ? own
                                         : 0;
    const unsigned stride =
        static_cast<unsigned>(valued ? args.channels : args.routing_columns + args.gain_columns);
    const unsigned hidden = static_cast<unsigned>(args.hidden);
    const int sequence = place.sequence + row;
    const unsigned low = static_cast<unsigned>(sequence < args.batch ? sequence : place.sequence);
    const unsigned high = static_cast<unsigned>(
        sequence + F::kOctet < args.batch ? sequence + F::kOctet : place.sequence);
    return {low * hidden,
            high * hidden,
            (static_cast<unsigned>(place.head) * stride + static_cast<unsigned>(column)) * hidden,
            part * static_cast<unsigned>(unit.span) * F::kChunk + piece * F::kOctet,
            (part * unit.octets + octet) * F::kBlockBytes + static_cast<unsigned>(lane) * 8u,
            live};
  }

  //: Whether a cell's slice has its chunk `chunk`: inside the slice's span and the hidden width.
  __device__ __forceinline__ static bool has(const DecodeArguments& args, const Cell& c, int chunk,
                                             int span) {
    return chunk < span
           && c.first + static_cast<unsigned>(chunk) * F::kChunk
                  < static_cast<unsigned>(args.hidden);
  }

  //: A cell's operands of its chunk `chunk`, asked a trip ahead of the steps that take them. A chunk the slice does
  //: not have reads its rows' starts, and its hidden states are zeroed at the step.
  __device__ __forceinline__ static Operands load(const DecodeArguments& args, const Cell& c,
                                                  const void* weights, int chunk, int span) {
    const unsigned at =
        has(args, c, chunk, span) ? c.first + static_cast<unsigned>(chunk) * F::kChunk : 0u;
    constexpr unsigned kElement = sizeof(__nv_bfloat16);
    return {ops::load_vec16_here(ops::gather_wide(args.hidden_states, c.low + at, kElement)),
            ops::load_vec16_here(ops::gather_wide(args.hidden_states, c.high + at, kElement)),
            ops::load_vec16_here(ops::gather_wide(weights, c.weights + at, kElement))};
  }

  //: A load's two steps: its first two words of each operand, then its last two.
  __device__ __forceinline__ static void steps(float* sums, const Operands& o, bool had) {
    const unsigned keep = had ? ~0u : 0u;
    ops::register_mma(sums, uint4{o.low.x & keep, o.low.y & keep, o.high.x & keep, o.high.y & keep},
                      uint2{o.weights.x, o.weights.y});
    ops::register_mma(sums, uint4{o.low.z & keep, o.low.w & keep, o.high.z & keep, o.high.w & keep},
                      uint2{o.weights.z, o.weights.w});
  }

  //: A projector warp's passes of a unit: four cells a pass, their sums stored in the unit's slot.
  __device__ __forceinline__ static void run(const DecodeArguments& args, const DecodeUnit& unit,
                                             const DecodePlace& place, ops::SmemAddr slot, int warp,
                                             int lane) {
    const int span = unit.span;
    const int cells = unit.cells();
    const void* weights = unit.kind == F::kValues ? static_cast<const void*>(args.value_weights)
                                                  : static_cast<const void*>(args.route_weights);
#pragma unroll 1
    for (int first = warp * F::kCells; first < cells; first += F::kFillCells) {
      Cell c[F::kCells];
      Operands even[F::kCells], odd[F::kCells];
      float sums[F::kCells][4] = {};
      static_for<F::kCells>([&](auto k) {
        constexpr int kAt = decltype(k)::value;
        c[kAt] = cell(args, unit, place, first + kAt, lane);
        even[kAt] = load(args, c[kAt], weights, 0, span);
        odd[kAt] = load(args, c[kAt], weights, 1, span);
      });
      //: A trip's steps take the operands the trip before it asked for, and it asks for the next trip's.
#pragma unroll 1
      for (int chunk = 0; chunk < span; chunk += 2) {
        static_for<F::kCells>([&](auto k) {
          constexpr int kAt = decltype(k)::value;
          steps(sums[kAt], even[kAt], has(args, c[kAt], chunk, span));
          even[kAt] = load(args, c[kAt], weights, chunk + 2, span);
        });
        static_for<F::kCells>([&](auto k) {
          constexpr int kAt = decltype(k)::value;
          steps(sums[kAt], odd[kAt], has(args, c[kAt], chunk + 1, span));
          odd[kAt] = load(args, c[kAt], weights, chunk + 3, span);
        });
      }
      static_for<F::kCells>([&](auto k) {
        constexpr int kAt = decltype(k)::value;
        //: A lane's sums of its row of the first eight sequences, then of the last eight.
        ops::store_shared_f32x2_if(slot + c[kAt].sums, sums[kAt][0], sums[kAt][1], c[kAt].live);
        ops::store_shared_f32x2_if(slot + c[kAt].sums + F::kSumBytes / 2, sums[kAt][2],
                                   sums[kAt][3], c[kAt].live);
      });
    }
  }
};

//: @region solve
template <class Bt>
struct DecodeSolve {
  using F = DecodeForm;

  //: An octet of a unit for one sequence: its slices' partial sums joined in order. A lane with no octet reads the
  //: unit's first and holds zeros: the loop holds no condition of the lane's.
  __device__ __forceinline__ static void join(const DecodeUnit& unit, ops::SmemAddr slot, int octet,
                                              int sequence, bool live, float* sums) {
    const unsigned first =
        static_cast<unsigned>((live ? octet : 0) * F::kBlockBytes
                              + sequence * F::kOctet * static_cast<int>(sizeof(float)));
    const unsigned stride = static_cast<unsigned>(unit.octets * F::kBlockBytes);
    static_for<F::kOctet>([&](auto k) { sums[decltype(k)::value] = 0.0f; });
#pragma unroll 1
    for (int part = 0; part < unit.slices; ++part) {
      const ops::SmemAddr at = slot + first + static_cast<unsigned>(part) * stride;
      const uint4 low = ops::load_shared_v4(at);
      const uint4 high = ops::load_shared_v4(at + sizeof(uint4));
      const unsigned word[F::kOctet] = {low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w};
      static_for<F::kOctet>([&](auto k) {
        constexpr int kAt = decltype(k)::value;
        sums[kAt] += __uint_as_float(word[kAt]);
      });
    }
    static_for<F::kOctet>([&](auto k) {
      constexpr int kAt = decltype(k)::value;
      sums[kAt] = live ? sums[kAt] : 0.0f;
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
    const unsigned row = static_cast<unsigned>((sequence * args.heads + place.head) * args.channels
                                               + unit.source + lane * F::kOctet);
    static_for<F::kOctet / 2>([&](auto p) {
      constexpr int kAt = decltype(p)::value;
      ops::store_global_u32_if(ops::gather_wide(args.values, row / 2 + kAt, sizeof(unsigned)),
                               ops::pack_bf16x2(sums[2 * kAt], sums[2 * kAt + 1]),
                               lane < unit.logits && lane * F::kOctet + 2 * kAt < unit.width);
    });
  }

  //: A row's biases as a lane holds them: its octet of logits', and the gains' of the outputs whose scales it stores.
  struct Biases {
    unsigned shift[F::kOctet], gain[F::kOctet];
  };

  //: A unit's biases, asked for before the warp waits for the unit's sums, each from an address the row has: none is
  //: under a lane's condition, and they land while the unit is projected.
  __device__ __forceinline__ static Biases ask(const DecodeArguments& args, const DecodeUnit& unit,
                                               const DecodePlace& place, int lane) {
    Biases out{};
    if (ops::lane_any(args.route_bias != nullptr && unit.kind != F::kValues)) {
      static_for<F::kOctet>([&](auto k) {
        constexpr int kAt = decltype(k)::value;
        const int logit = lane * F::kOctet + kAt;
        const unsigned column = static_cast<unsigned>(
            place.head * args.routing_columns + unit.source + (logit < unit.width ? logit : 0));
        out.shift[kAt] = ops::load_global_u32(
            static_cast<const unsigned*>(ops::gather_wide(args.route_bias, column, sizeof(float))));
      });
    }
    if (ops::lane_any(unit.gained)) {
      static_for<F::kOctet>([&](auto k) {
        constexpr int kAt = decltype(k)::value;
        const int output = lane * F::kOctet + kAt;
        const int slot = unit.gain[output < unit.outputs ? output : 0];
        const unsigned column = static_cast<unsigned>(
            place.head * args.gain_columns + (output < unit.outputs && slot >= 0 ? slot : 0));
        out.gain[kAt] = ops::load_global_u32(
            static_cast<const unsigned*>(ops::gather_wide(args.gain_bias, column, sizeof(float))));
      });
    }
    return out;
  }

  //: A row of one sequence: its solve across the lanes, an octet a lane, and its stores.
  __device__ __forceinline__ static void row(const DecodeArguments& args, const DecodeUnit& unit,
                                             const DecodePlace& place, int sequence, int lane,
                                             float* x, const float* gains, const Biases& asked) {
    const int width = unit.width;
    const unsigned* shift = asked.shift;
    const unsigned* bias = asked.gain;
    int side[F::kOctet], slot[F::kOctet];
    static_for<F::kOctet>([&](auto k) {
      constexpr int kAt = decltype(k)::value;
      const int output = lane * F::kOctet + kAt;
      const int held = output < unit.outputs ? output : 0;
      side[kAt] = unit.side[held];
      slot[kAt] = output < unit.outputs ? unit.gain[held] : -1;
    });
    //: A logit past the row's width is absent: under every threshold, and nothing in an exponential's sum.
    static_for<F::kOctet>([&](auto k) {
      constexpr int kAt = decltype(k)::value;
      x[kAt] = lane * F::kOctet + kAt < width ? x[kAt] + __uint_as_float(shift[kAt]) : -INFINITY;
    });
    float top[1] = {fmaxf(fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])),
                          fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7])))};
    across(unit, top, [](float a, float b) { return fmaxf(a, b); });

    float y[F::kOctet];
    float value = 0.0f;
    if (ops::lane_any(unit.kind == kSoftmax)) {
      const float base = -top[0] * kLog2e;
      float own[2] = {};
      static_for<F::kOctet>([&](auto k) {
        constexpr int kAt = decltype(k)::value;
        y[kAt] = ops::exp2_approx(fmaf(x[kAt], kLog2e, base));
        own[kAt % 2] += y[kAt];
      });
      float sum[1] = {own[0] + own[1]};
      across(unit, sum, [](float a, float b) { return a + b; });
      value = ops::rcp_approx(sum[0]);
    } else {
      const bool squared = unit.kind == kEntmax15;
      const int sweeps = squared ? kSweeps15 : kSweeps2;
      float threshold = top[0] - 1.0f;
#pragma unroll 1
      for (int sweep = 0; sweep < sweeps; ++sweep) {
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
        //: The exact threshold of the logits above this one: entmax's from their squares' sum at 4, sparsemax's
        //: from their sum at 1.
        const float root =
            ops::sqrt_approx(fmaxf(fmaf(total[0], total[0], -total[2] * (total[1] - 4.0f)), 0.0f));
        const float step = squared ? total[0] - root : total[0] - 1.0f;
        threshold += step * ops::rcp_approx(total[2]);
      }
      const float reach = top[0] - threshold, unit_of = ops::rcp_approx(reach);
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

    //: The row's planes: its token's line of each block, eight digits a lane, and zeros in the tile's other lines.
    const auto& level = args.level[unit.level];
    const int blocks = args.aligned[unit.level] / F::kBlockDigits;
    const unsigned tile = F::kTileTokens * F::kLineBytes;
#pragma unroll 1
    for (int output = 0; output < unit.outputs; ++output) {
      const int side = unit.side[output];
      const unsigned index =
          plane(args, sequence, place.head, side) * static_cast<unsigned>(blocks);
      auto* rows = level.digits[side != 0];
      ops::store_global_u64_if(ops::gather_wide(rows, (index + lane / 2) * tile / 8 + lane % 2, 8u),
                               uint2{digits[0], digits[1]}, lane < 2 * blocks);
#pragma unroll 1
      for (int block = 0; block < blocks; ++block) {
        const unsigned line = (index + block) * F::kTileTokens + 1 + lane;
        ops::store_global_u128_if(ops::gather_wide(rows, line, F::kLineBytes),
                                  uint4{0u, 0u, 0u, 0u}, true);
        ops::store_global_u128_if(ops::gather_wide(rows, line + F::kLanes, F::kLineBytes),
                                  uint4{0u, 0u, 0u, 0u}, lane + 1 < F::kLanes);
      }
    }
    //: Its scale in each plane, a first level's times its side's gain: a lane stores the outputs whose gains it holds.
    static_for<F::kOctet>([&](auto k) {
      constexpr int kAt = decltype(k)::value;
      //: Every lane forms the gain where this is written: a choice of whether to form it would split the warp.
      const float formed = ops::opaque(softplus(gains[kAt] + __uint_as_float(bias[kAt])));
      const float gain = slot[kAt] >= 0 ? formed : 1.0f;
      ops::store_global_u32_if(
          ops::gather_wide(level.scale[side[kAt] != 0],
                           plane(args, sequence, place.head, side[kAt]), sizeof(float)),
          __float_as_uint(value * gain), lane * F::kOctet + kAt < unit.outputs);
    });
  }

  //: A solver warp's unit for its sequence: the sums taken out of the slot, which is then released, and the solve. A
  //: warp whose sequence the call does not have releases the slot and takes nothing.
  __device__ __forceinline__ static void run(const DecodeArguments& args, const DecodeUnit& unit,
                                             const DecodePlace& place, ops::SmemAddr slot,
                                             int released, int member, int lane,
                                             const Biases& asked) {
    const int sequence = place.sequence + member;
    //: What the warp branches on is voted, so the branch is the whole warp's.
    if (!ops::lane_any(sequence < args.batch)) {
      ops::rendezvous_arrive(released, F::kThreads);
      return;
    }
    float sums[F::kOctet], gains[F::kOctet];
    join(unit, slot, lane, member, lane < unit.logits, sums);
    join(unit, slot, unit.logits + lane, member, unit.logits + lane < unit.octets, gains);
    ops::rendezvous_arrive(released, F::kThreads);
    if (ops::lane_any(unit.kind == F::kValues)) {
      values(args, unit, place, sequence, lane, sums);
    } else {
      row(args, unit, place, sequence, lane, sums, gains, asked);
    }
  }
};

//: @region entry
//: The decode CTA: its units in turn through the ring, a unit's solve under the next unit's projection.
template <class Bt>
__device__ __forceinline__ void decode_cta(const DecodeArguments& args, int thread,
                                           unsigned block) {
  using F = DecodeForm;
  using S = DecodeStorage<Bt>;
  const int warp = ops::warp_uniform(thread / F::kLanes);
  const int lane = thread % F::kLanes;
  const DecodePlace place = DecodePlace::of(args, block);
  //: A slot's hand-offs are named barriers: a waiting warp is parked, and issues nothing until its unit's sums land.
  int at = 0;
  bool reused = false;
  if (warp >= F::kProjectors) {
    ops::registers_down<F::kSolverRegisters>();
#pragma unroll 1
    for (int i = 0; i < place.units; ++i) {
      const auto& unit = args.unit[place.first + i];
      const auto asked = DecodeSolve<Bt>::ask(args, unit, place, lane);
      ops::rendezvous_group(DecodeEdge::ready(at), F::kThreads);
      DecodeSolve<Bt>::run(args, unit, place, S::slot(args, at), DecodeEdge::released(at),
                           warp - F::kProjectors, lane, asked);
      at = at + 1 == args.ring ? 0 : at + 1;
    }
  } else {
    ops::registers_up<F::kProjectorRegisters>();
#pragma unroll 1
    for (int i = 0; i < place.units; ++i) {
      //: A slot's next row waits for the solvers of the row before it there.
      if (reused) ops::rendezvous_group(DecodeEdge::released(at), F::kThreads);
      DecodeProject<Bt>::run(args, args.unit[place.first + i], place, S::slot(args, at), warp,
                             lane);
      ops::publish_fence();
      ops::rendezvous_arrive(DecodeEdge::ready(at), F::kThreads);
      at = at + 1 == args.ring ? 0 : at + 1;
      reused = reused || at == 0;
    }
  }
}

}  // namespace fsla::produce::blackwell
