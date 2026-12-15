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
  unsigned first, units, commands, steps, k, block;
  bool last;

  __host__ __device__ static constexpr uint4 disabled(unsigned tile, unsigned span) {
    const unsigned first = tile & 63;
    const unsigned last = first + span;
    const auto mask = [&](unsigned r) { return r >= first && r < last ? 0u : ~0u; };
    return {mask(0), mask(16), mask(32), mask(48)};
  }

  __host__ __device__ void open(const plan::CarrySlot& slot) {
    first = slot.origin & 255;
    const auto extent = FrameExtent::unpack(slot.origin);
    steps = extent.steps;
    last = extent.last;
    units = slot.units;
    commands = slot.commands;
  }

  __host__ __device__ constexpr bool advance(unsigned slabs) {
    k += kBurst;
    if (k < steps) return false;
    k = 0;
    if (++block < slabs) return false;
    block = 0;
    return true;
  }
};

struct ReadBurst {
  unsigned commands, units, k;
  bool last;

  __host__ __device__ void open(const plan::CarrySlot& slot) {
    commands = slot.commands;
    units = slot.units;
    last = FrameExtent::unpack(slot.origin).last;
  }

  __host__ __device__ constexpr bool advance(unsigned runs) {
    k += kBurst;
    if (units && k < runs) return false;
    k = 0;
    return true;
  }
};

//: FIXED by the 128 tensor lanes. The two halves occupy alternating 16-lane stripes.
inline constexpr unsigned kHalfOffset = 16u << 16;
inline constexpr unsigned kM = kGroupWarps * ops::kBallotLanes;

template <class Bt, int Depth, int Share>
struct Issue {
  using T = Tensor<Share>;
  using S = Storage<Bt, Depth, Share>;
  ops::TensorAddress base;
  unsigned payload, ones, image, low, high;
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
            static_cast<unsigned>(plan.rings.writer_units[0]),
            static_cast<unsigned>(plan.rings.writer_units[1]),
            fold,
            max(1u, fold / kM),
            read / 16,
            digit(box.read, axis),
            box.skew_mask,
            ops::TensorInstruction::bf16<T::kN>(fold >= kM ? kM : kM / 2)};
  }

  __device__ ops::MatrixDescriptor value(unsigned start, unsigned unit, unsigned size) const {
    if (unit >= size) unit -= size;
    const auto line = start + unit * (S::kValueBytes / 16);
    return ops::MatrixDescriptor::mn<Share * 2>(line, ones - line, Share);
  }

  //: @region fold_step
  __device__ void fold(const FoldBurst& job, unsigned step, int stream) const {
    const unsigned row = Command::next(job.commands).row;
    const unsigned half = (row & 64) << 14;
    const auto a = base + half + T::kFold + T::operand(step);
    const auto d = base + half + ((row >> 7) + job.block) * T::kN;
    const unsigned size = stream ? high : low;
    const unsigned start = payload + (stream ? low * (S::kValueBytes / 16) : 0);
    unsigned commands = job.commands, offset = 0;
#pragma unroll 1
    do {
      const auto part = Command::next(commands);
      const auto mask = FoldBurst::disabled(part.row, span);
      const unsigned unit = job.first + offset + job.k;
      if (job.k < part.units) {
        ops::tensor_mma(d, a, value(start, unit, size), instruction, mask, true);
        if (job.k + 1 < part.units)
          ops::tensor_mma(d, a + T::operand(1), value(start, unit + 1, size), instruction, mask,
                          true);
      }
      offset += part.units;
      commands >>= 8;
    } while (offset < job.units);
  }

  __device__ ops::MatrixDescriptor published(unsigned row) const {
    const unsigned skew = (row >> skew_shift) & skew_mask;
    const auto line = image + (row >> 4) * (2 * T::kN + 8) + skew;
    return ops::MatrixDescriptor::mn<0>(line, T::kN + 1, 8);
  }

  //: @region read_step
  __device__ void read(const ReadBurst& job, unsigned step, int bank) const {
    const auto half = base + bank * kHalfOffset;
    const auto a = half + T::kRead + T::operand(step);
    const auto d = half + T::kOutput;
    constexpr auto kRead = ops::TensorInstruction::bf16<T::kN>(kM / 2);
    unsigned commands = job.commands, offset = 0;
#pragma unroll 1
    do {
      const auto part = Command::next(commands);
      const auto mask = FoldBurst::disabled(offset * 16, part.units * 16);
      const unsigned row = part.row + job.k * 16;
      ops::tensor_mma(d, a, published(row), kRead, mask, job.k != 0);
      if (runs > 1) ops::tensor_mma(d, a + T::operand(1), published(row + 16), kRead, mask, true);
      offset += part.units;
      commands >>= 8;
    } while (offset < job.units);
  }
};

}  // namespace fsla::carry::blackwell
