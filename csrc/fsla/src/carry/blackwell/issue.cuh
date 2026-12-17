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
  __host__ __device__ static constexpr uint4 ranks(unsigned start, unsigned count) {
    const auto word = [&](unsigned i) { return start <= i && i < start + count ? 0u : ~0u; };
    return {word(0), word(1), word(2), word(3)};
  }
};

//: A byte cursor and its phase advance together. Header and A reuse are independent.
template <class Element, unsigned Count>
struct IssueCursor {
  ops::SmemAddr address;
  ops::SmemAddr limit;
  unsigned phase;

  __device__ static IssueCursor open(Element* begin) {
    const auto address = ops::smem_addr(begin);
    return {address, address + static_cast<unsigned>(Count * sizeof(Element)), 0};
  }

  __host__ __device__ constexpr void advance() {
    address += sizeof(Element);
    const bool wrap = address == limit;
    if (wrap) address -= Count * sizeof(Element);
    phase ^= wrap;
  }
};

using InputCursor = IssueCursor<plan::CarrySlot, plan::CarryLayout::kHeaders>;

struct WriterInput {
  InputCursor input;
  ops::MatrixDescriptor value;
};

struct OperandCursor {
  unsigned offset, phase;

  __host__ __device__ constexpr void advance() {
    offset += sizeof(Exchange);
    if (offset == sizeof(Exchange) * kFoldStages) {
      offset = 0;
      phase ^= 1;
    }
  }

  __host__ __device__ constexpr unsigned column() const {
    static_assert(sizeof(Exchange) == kBurst * 8);
    return offset;
  }
};

struct FoldBurst {
  uint4 tags;
  unsigned block;

  __device__ void open(InputCursor input) {
    tags = ops::load_shared_v4(input.address + offsetof(plan::CarrySlot, stripe));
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
  ops::TensorInstruction instruction;

  __device__ static Issue open(const Arguments& args, unsigned tensor) {
    const auto& plan = *args.record;
    unsigned fold = 1;
    static_for<Depth>([&](auto i) { fold *= plan.fold.extent[i]; });
    const unsigned values = (S::payload(0) & 0x3ffffu) >> 4;
    const unsigned ones = values + S::ones(plan.rings) / 16;
    const unsigned second = values + plan.rings.writer_units[0] * (S::kValueBytes / 16);
    return {{tensor},
            {ops::MatrixDescriptor::mn<Share * 2>(values, ones - values, Share),
             ops::MatrixDescriptor::mn<Share * 2>(second, ones - second, Share)},
            fold,
            max(1u, fold / kM),
            ops::TensorInstruction::bf16<T::kN>(fold >= kM ? kM : kM / 2)};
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
      const auto part = Stripe::unpack(words[rank]);
      constexpr unsigned first = 16 * decltype(rank)::value;
      const auto mask = StripeMask::ranks(rank, span / S::kUnit);
      const auto descriptor = value(start, part.start);
      const bool leader = issuer && !(first & (span - 1));
      ops::tensor_mma(d, a, descriptor, instruction, mask, true, leader && part.count);
      ops::tensor_mma(d, a + T::operand(1), value(descriptor, 1), instruction, mask, true,
                      leader && part.count > 16);
    });
  }

  //: @region issue
  __device__ void run(Handoffs& edges, plan::CarrySlot* slots, int windows, int writers,
                      bool issuer) const {
    const auto front = InputCursor::open(slots);
    WriterInput active{front, writer[0]};
    WriterInput other{InputCursor::open(slots + plan::CarryLayout::kHeaders), writer[1]};
    const auto ring = ops::smem_addr(edges.fold);
    OperandCursor stage{};
#pragma unroll 1
    for (int window = 0; window < windows; ++window) {
      ops::mbar_wait_suspended(ops::smem_addr(&edges.image.ready), window & 1);
      int left = writers;
#pragma unroll 1
      do {
        ops::mbar_wait_suspended(active.input.address + offsetof(plan::CarrySlot, header_ready),
                                 active.input.phase);
        FoldBurst update{};
        update.open(active.input);
        ops::warp_sync();
        ops::mbar_wait_suspended(active.input.address + offsetof(plan::CarrySlot, values_ready),
                                 active.input.phase);
#pragma unroll 1
        do {
          const auto operand = ring + stage.offset;
          ops::mbar_wait_suspended(operand, stage.phase);
          ops::after_tensor_handoff();
          fold(update, stage.column(), active.value, issuer);
          ops::commit_tensor(operand + offsetof(Exchange, released), issuer);
          stage.advance();
        } while (ops::lane_all(!update.advance(slabs)));
        ops::commit_tensor(active.input.address + offsetof(plan::CarrySlot, released), issuer);
        const auto tag = Stripe::unpack(update.tags.x);
        const bool change = !tag.more && left == 2;
        left -= tag.last;
        active.input.advance();
        if (change || (!left && active.input.limit != front.limit)) {
          const auto saved = active;
          active = other;
          other = saved;
        }
      } while (ops::lane_all(left != 0));
      ops::commit_tensor(ops::smem_addr(&edges.image.released), issuer);
    }
  }
};

}  // namespace fsla::carry::blackwell
