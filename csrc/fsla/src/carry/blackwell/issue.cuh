// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The issuing thread retains one partial contraction on either side (docs/guides/blackwell/carry.md).
#pragma once

#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/queue.cuh"
#include "carry/blackwell/storage.cuh"
#include "common/atoms/mma.cuh"

namespace fsla::carry::blackwell {

struct FoldBurst {
  unsigned row, first, units, capacity, values, k, block;
  uint4 disable;

  __host__ __device__ static constexpr uint4 disabled(unsigned tile, unsigned span) {
    const unsigned first = tile & 63;
    const unsigned last = first + span;
    const auto mask = [&](unsigned r) { return r >= first && r < last ? 0u : ~0u; };
    return {mask(0), mask(16), mask(32), mask(48)};
  }

  __device__ void open(const plan::CarrySlot& slot, unsigned span, unsigned payload) {
    row = slot.tile;
    first = slot.start;
    units = (slot.count + 15u) >> 4;
    capacity = slot.capacity;
    values = payload + slot.values / 16;
    disable = disabled(row, span);
  }

  __host__ __device__ constexpr bool advance(unsigned slabs) {
    k += kBurst;
    if (k < units) return false;
    k = 0;
    if (++block < slabs) return false;
    block = 0;
    return true;
  }
};

struct ReadBurst {
  unsigned first, k;
};

//: FIXED by the 128 tensor lanes. The two halves occupy alternating 16-lane stripes.
inline constexpr unsigned kHalfOffset = 16u << 16;
inline constexpr unsigned kM = kGroupWarps * ops::kBallotLanes;

template <class Bt, int Depth, int Share>
struct Issue {
  using T = Tensor<Share>;
  using S = Storage<Bt, Depth, Share>;
  ops::TensorAddress base;
  unsigned payload, ones, image;
  unsigned span, slabs, runs, skew_shift, skew_mask;
  ops::TensorInstruction instruction;

  __device__ static Issue open(const Arguments& args, unsigned tensor) {
    const auto& plan = *args.record;
    unsigned fold = 1, read = 1;
    const auto axis = plan.fold.order[0];
    static_for<Depth>([&](auto i) {
      fold *= plan.fold.extent[i];
      read *= plan.read.extent[i];
    });
    const auto box = Box<Depth>::at(args.grid, plan, blockIdx.x);
    const unsigned values = (S::payload(0) & 0x3ffffu) >> 4;
    const unsigned published = (ops::smem_addr(S::Tiles::template get<Image>()) & 0x3ffffu) >> 4;
    return {{tensor},
            values,
            values + S::ones(plan.rings) / 16,
            published,
            fold,
            max(1u, fold / kM),
            read / 16,
            digit(box.read, axis),
            box.skew_mask,
            ops::TensorInstruction::bf16<T::kN>(fold >= kM ? kM : kM / 2)};
  }

  //: @region fold_step
  __device__ void fold(const FoldBurst& job, unsigned step, unsigned delta) const {
    const unsigned half = (job.row & 64) << 14;
    unsigned at = job.first + job.k + delta;
    if (at >= job.capacity) at -= job.capacity;
    const auto line = job.values + at * (S::kValueBytes / 16);
    const auto b = ops::MatrixDescriptor::mn<Share * 2>(line, ones - line, Share);
    const auto a = base + half + T::kFold + T::operand(step + delta);
    const auto d = base + half + ((job.row >> 7) + job.block) * T::kN;
    ops::tensor_mma(d, a, b, instruction, job.disable, true);
  }

  //: @region read_step
  __device__ void read(const ReadBurst& job, unsigned step, int bank, unsigned delta) const {
    const unsigned k = job.k + delta;
    const auto row = job.first + k * 16;
    const unsigned skew = (row >> skew_shift) & skew_mask;
    const auto line = image + (row >> 4) * (2 * T::kN + 8) + skew;
    const auto b = ops::MatrixDescriptor::mn<0>(line, T::kN + 1, 8);
    const auto half = base + bank * kHalfOffset;
    const auto a = half + T::kRead + T::operand(step + delta);
    const auto d = half + T::kOutput;
    constexpr auto kRead = ops::TensorInstruction::bf16<T::kN>(kM / 2);
    ops::tensor_mma(d, a, b, kRead, {}, k != 0);
  }
};

}  // namespace fsla::carry::blackwell
