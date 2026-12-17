// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One issuer orders all updates of the persistent state (docs/guides/blackwell/carry.md).
#pragma once

#include <cstddef>

#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/queue.cuh"
#include "carry/blackwell/storage.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/mma.cuh"

namespace fsla::carry::blackwell {

//: Each mask word disables one complete 16-row stripe.
struct StripeMask {
  //: Only a tile's first stripe issues the steps shared by all its ranks.
  __host__ __device__ static constexpr Stripe leader(unsigned tag, unsigned first, unsigned span) {
    return Stripe::unpack(tag, (first & (span - 1)) ? 0u : Stripe::kCountMask);
  }

  __host__ __device__ static constexpr unsigned word(unsigned start, unsigned count,
                                                     unsigned rank) {
    return rank - start < count ? 0u : ~0u;
  }
};

struct FoldBurst {
  uint4 tags;
  unsigned block;

  __device__ void open(ops::SmemAddr input) {
    tags = ops::load_shared_v4(input + offsetof(plan::CarrySlot, stripe));
  }

  __host__ __device__ constexpr bool advance(unsigned slabs) {
    if (++block < slabs) return false;
    block = 0;
    return true;
  }
};

//: FIXED by the 128 tensor lanes of a full state slab.
inline constexpr unsigned kM = kGroupWarps * ops::kBallotLanes;

template <class Bt, int Depth, int Share>
struct Issue {
  using T = Tensor<Share>;
  using S = Storage<Bt, Depth, Share>;
  ops::TensorAddress base;
  ops::MatrixDescriptor writer[2];
  unsigned span, slabs;
  uint4 masks[kGroupWarps];
  ops::TensorInstruction instruction;

  __device__ static Issue open(const Arguments& args, unsigned tensor, unsigned lane) {
    const auto& plan = *args.record;
    unsigned fold = 1;
    static_for<Depth>([&](auto i) { fold *= plan.fold.extent[i]; });
    const unsigned values = (S::payload(0) & 0x3ffffu) >> 4;
    const unsigned ones = values + S::ones(plan.rings) / 16;
    const unsigned second = values + plan.rings.writer_units[0] * (S::kValueBytes / 16);
    Issue result{{tensor},
                 {ops::MatrixDescriptor::mn<Share * 2>(values, ones - values, Share),
                  ops::MatrixDescriptor::mn<Share * 2>(second, ones - second, Share)},
                 fold,
                 max(1u, fold / kM),
                 {},
                 ops::TensorInstruction::bf16<T::kN>(fold >= kM ? kM : kM / 2)};
    //: Lanes 0 through 15 compute one word of the four immutable disable masks each.
    const auto word = StripeMask::word(lane / kGroupWarps, fold / S::kUnit, lane % kGroupWarps);
    static_for<kGroupWarps>([&](auto rank) {
      const int first = rank * kGroupWarps;
      result.masks[rank] = {ops::lane_broadcast(word, first), ops::lane_broadcast(word, first + 1),
                            ops::lane_broadcast(word, first + 2),
                            ops::lane_broadcast(word, first + 3)};
    });
    return result;
  }

  //: Only the low word changes. Its two fields count lines to the operand and to the ones tile.
  __host__ __device__ static constexpr ops::MatrixDescriptor shift(ops::MatrixDescriptor b,
                                                                   unsigned delta) {
    return {(b.value & 0xffffffff00000000ull) | (static_cast<unsigned>(b.value) + delta)};
  }

  __host__ __device__ static constexpr ops::MatrixDescriptor value(ops::MatrixDescriptor start,
                                                                   unsigned unit) {
    constexpr unsigned kStep = (S::kValueBytes / 16) * (1u - (1u << 16));
    return shift(start, unit * kStep);
  }

  //: @region fold_step
  __device__ void fold(const FoldBurst& job, unsigned column, ops::MatrixDescriptor start,
                       bool issuer) const {
    const auto tags = job.tags;
    const unsigned row = Stripe::unpack(tags.x).row;
    const unsigned half = (row & 64) << 14;
    const auto a = base + half + T::kFold + column;
    const auto d = base + half + ((row >> 7) + job.block) * T::kN;
    const unsigned words[] = {tags.x, tags.y, tags.z, tags.w};
    static_for<kGroupWarps>([&](auto rank) {
      constexpr unsigned first = S::kUnit * decltype(rank)::value;
      const auto mask = masks[rank];
      const auto part = StripeMask::leader(words[rank], first, span);
      const auto descriptor = value(start, part.start);
      ops::tensor_mma<0>(d, a, descriptor, instruction, mask, true, issuer, part.count);
      ops::tensor_mma<S::kUnit>(d, a + T::operand(1), value(descriptor, 1), instruction, mask, true,
                                issuer, part.count);
    });
  }

  //: @region issue
  __device__ void run(Handoffs& edges, plan::CarrySlot* slots, int windows, int writers,
                      bool issuer) const {
    const auto headers = ops::lane_broadcast(ops::smem_addr(slots), 0);
    const auto ring = ops::smem_addr(edges.fold);
    Writers sources{};
    unsigned issued = 0;
#pragma unroll 1
    for (int window = 0; window < windows; ++window) {
      ops::mbar_wait_suspended(ops::smem_addr(&edges.image.ready), window & 1);
      sources.begin(writers);
#pragma unroll 1
      do {
        const auto turn = sources.turn();
        const auto index = sources.stream * plan::CarryLayout::kHeaders + turn.index();
        const unsigned address = headers + index * sizeof(plan::CarrySlot);
        const auto start = sources.stream ? writer[1] : writer[0];
        ops::mbar_wait_suspended(address + offsetof(plan::CarrySlot, header_ready), turn.phase());
        FoldBurst update{};
        update.open(address);
        ops::warp_sync();
        const auto tag = Stripe::unpack(update.tags.x);
        sources.advance(tag.last, tag.more);
        ops::mbar_wait_suspended(address + offsetof(plan::CarrySlot, values_ready), turn.phase());
#pragma unroll 1
        do {
          const FoldStage stage{issued++};
          const unsigned operand = ring + stage.index() * sizeof(Exchange);
          ops::mbar_wait_suspended(operand, stage.phase());
          ops::after_tensor_handoff();
          fold(update, T::operand(stage.index() * kBurst), start, issuer);
          ops::commit_tensor(operand + offsetof(Exchange, released), issuer);
        } while (ops::lane_all(!update.advance(slabs)));
        ops::commit_tensor(address + offsetof(plan::CarrySlot, released), issuer);
      } while (ops::lane_all(sources.pending != 0));
      ops::commit_tensor(ops::smem_addr(&edges.image.released), issuer);
    }
  }
};

}  // namespace fsla::carry::blackwell
