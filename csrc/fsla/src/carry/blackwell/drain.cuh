// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A warp releases its output stripe before issuing reductions (docs/guides/blackwell/carry.md).
#pragma once

#include "carry/blackwell/issue.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/reduce.cuh"

namespace fsla::carry::blackwell {

struct Output {
  float* num;
  float* den;
  bool live;
};

template <class Bt, int Depth, int Share, int Window>
struct Drain {
  using S = Storage<Bt, Depth, Share>;
  using T = Tensor<Share>;
  const Arguments& args;
  ops::TensorAddress base;
  ops::SmemAddr tokens;
  unsigned first, rank, lane, channel, stride;
  float* num;

  __device__ static Drain open(const Arguments& args, unsigned block, unsigned tensor,
                               unsigned rank, unsigned lane) {
    const auto head = block >> (args.grid.slice_bits + args.grid.total - args.grid.volume);
    const auto slice = block & ((1u << args.grid.slice_bits) - 1);
    const auto& plan = *args.record;
    const auto stream = S::stream(plan.rings, plan.fold.lines, plan.read.lines, kReader);
    return {args,
            {tensor + (rank << 21) + T::kOutput},
            S::payload(stream.tokens),
            args.batch.first(head, args.tokens),
            rank,
            lane,
            slice * Share,
            static_cast<unsigned>(args.group) * args.channels,
            args.num + slice * Share + 2 * (lane % 4)};
  }

  __device__ Output address(unsigned window, unsigned entry, bool live) const {
    const unsigned token = window * Window + entry % Window;
    const unsigned reader = entry / Window;
    const unsigned writer = first + token * args.batch.heads;
    const unsigned within = reader * args.channels;
    const auto offset = static_cast<std::uint64_t>(writer) * stride + within;
    const auto row =
        static_cast<std::uint64_t>(writer) * static_cast<unsigned>(args.group) + reader;
    return {num + offset, args.den + row, live};
  }

  __device__ void release(Exchange& output, plan::CarrySlot& input) const {
    ops::before_tensor_handoff();
    ops::warp_sync();
    if (lane == 0) {
      ops::mbar_arrive(ops::smem_addr(&output.released));
      ops::mbar_arrive(ops::smem_addr(&input.released));
    }
  }

  template <unsigned Row, int Octet = 0>
  __device__ void add_channels(const Output& row, const ops::TensorStripe<Share / 8>& stripe,
                               unsigned channels) const {
    constexpr int kCount = Share / 8 - Octet;
    if (Octet == 0 && channels >= Share) {
      static_for<kCount>([&](auto j) {
        constexpr int kOffset = (Octet + decltype(j)::value) * 4 + Row * 2;
        ops::red_global_add_v2_f32(row.num + 8 * (Octet + j), stripe.data[kOffset],
                                   stripe.data[kOffset + 1]);
      });
    } else {
      constexpr int kOffset = Octet * 4 + Row * 2;
      ops::red_global_add_v2_f32(row.num + 8 * Octet, stripe.data[kOffset],
                                 stripe.data[kOffset + 1]);
      if constexpr (kCount > 2) {
        if (channels > 8 * (Octet + 1)) add_channels<Row, Octet + 1>(row, stripe, channels);
      }
    }
  }

  //: @region output
  __device__ bool extract(Bank bank, Exchange& output, plan::CarrySlot& input) const {
    const auto word = input.stripe[rank];
    const auto stripe = Stripe::unpack(word);
    const bool end = FrameExtent::unpack(word).last;
    const auto count = stripe.count;
    if (ops::lane_all(count == 0)) {
      release(output, input);
      return end;
    }

    ops::after_tensor_handoff();
    const auto tile = base + bank.index() * kHalfOffset;
    const auto data = ops::read_tensor_stripe<Share / 8>(tile);
    const auto mass = ops::read_tensor_stripe<1>(tile + Share);
    const unsigned unit = stripe.start;
    const auto ids = tokens + (unit * 16 + lane / 4) * 4;
    const bool low = lane / 4 < count;
    const bool high = lane / 4 + 8 < count;
    const auto a = ops::load_shared_u32_if(ids, low);
    const auto b = ops::load_shared_u32_if(ids + 8 * 4, high);
    const auto x = address(input.window, a, low);
    const auto y = address(input.window, b, high);
    ops::tensor_reads_done();
    release(output, input);

    //: @region reductions
    const bool owner = channel == 0 && lane % 4 == 0;
    const unsigned channels = ops::warp_uniform(static_cast<unsigned>(args.channels) - channel);
    if (!x.live) return end;
    add_channels<0>(x, data, channels);
    if (y.live) {
      add_channels<1>(y, data, channels);
      if (owner) {
        ops::red_global_add_f32(x.den, mass.data[0]);
        ops::red_global_add_f32(y.den, mass.data[2]);
      }
    } else {
      ops::red_global_add_f32_if(x.den, mass.data[0], owner);
    }
    return end;
  }
};

}  // namespace fsla::carry::blackwell
