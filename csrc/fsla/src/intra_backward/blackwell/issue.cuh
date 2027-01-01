// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Independent issuers follow the same logical walk and own disjoint tensor writes.
#pragma once

#include "common/static_for.cuh"
#include "intra_backward/blackwell/walk.cuh"

namespace fsla::intra_backward::blackwell {

template <int kDepth, int Widest, int kChannels>
struct Issue {
  using Descriptor = ops::MatrixDescriptor;
  using Instruction = ops::TensorInstruction;
  static constexpr bool kNarrow = Widest == Layout::kBlockDigits;
  static constexpr int kSlices = (Widest + Layout::kSliceDigits - 1) / Layout::kSliceDigits;
  static constexpr int kExpandedPitch = 2 * kPanel * Layout::kBlockDigits;
  static constexpr int kExpandedBase =
      layout::rounded(kPanel * kDepth * Layout::kBlockDigits, layout::kLine);

  const Walk& job;
  Handoffs& edges;
  bool lead;
  resource::Ring gram_slot{}, weight{};
  resource::Visit<Layout::kSwapSlots> swap{};
  resource::Visit<1> dot_slot{};

  __device__ ops::TensorAddress column(int offset) const { return {job.tensor + offset}; }

  __device__ void commit(Signal& bar) const { ops::commit_tensor(ops::smem_addr(&bar), lead); }

  __device__ void dot(const Item& at) {
    edges.dot.reserve(dot_slot.parity());
    ops::after_tensor_handoff();
    constexpr auto kInstruction = Instruction::bf16_shared(kPanel, kRows);
    constexpr int kSteps = kChannels / Layout::kStepTokens;
    const auto a = job.origin + job.pitch.owner(at.owner);
    const auto b = job.vector(at.vector.stage());
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      const auto left = Descriptor::k_planes(plane(a, kRows, 2 * step) / kLineBytes, kRows);
      const auto right = Descriptor::k_planes(plane(b, kPanel, 2 * step) / kLineBytes, kPanel);
      ops::tensor_mma_shared(column(kDot), left, right, kInstruction, step != 0,
                             lead && step * Layout::kStepTokens < job.args.channels);
    }
    commit(edges.dot.ready);
    dot_slot.advance();
  }

  __device__ unsigned expanded(int l) const {
    if constexpr (kNarrow) return kExpandedBase + l * kExpandedPitch;
    return job.family.levels[l].wide;
  }

  __device__ void gram(const Item& at, int l, int& slice, Batch batch) {
    const auto& level = job.family.levels[l];
    const auto base = job.route(at.route.stage());
    auto& dst = edges.grams[batch.stage(gram_slot)];
    if (batch.opens()) {
      dst.reserve(gram_slot.parity());
      ops::after_tensor_handoff();
    }

    const auto d = column(kGram + batch.tile(gram_slot) * kPanel);
    const auto first = column(job.input(at.owner, slice));
    if constexpr (kNarrow) {
      const auto b = Descriptor::k_planes((base + expanded(l)) / kLineBytes, kPanel);
      ops::tensor_mma<0>(d, first, b, Instruction::bf16_rows<kPanel>(kRows), uint4{}, false, lead,
                         1);
      ++slice;
    } else {
      const auto raw = base + level.raw;
      const auto blank = job.origin + zero_offset(job.args.grid);
      const auto b = level.width == Layout::kBlockDigits
                         ? Descriptor::k_planes(raw / kLineBytes, (blank - raw) / kLineBytes)
                         : Descriptor{level.gram.value + raw / kLineBytes};
      const int steps = (level.width + Layout::kSliceDigits - 1) / Layout::kSliceDigits;
      const int available = job.stripe.resident() - slice;
      const int held = available <= 0 ? 0 : (available < steps ? available : steps);
      constexpr auto kInstruction = Instruction::u8<kPanel>(kRows);
      constexpr int kPerPanel = Layout::kLineBytes / Layout::kSliceDigits;
      auto operand = [&](int k) {
        return Descriptor{b.value + (k / kPerPanel) * kPanel * (Layout::kLineBytes / kLineBytes)
                          + (k % kPerPanel) * (Layout::kSliceDigits / kLineBytes)};
      };
#pragma unroll
      for (int k = 0; k < kSlices; ++k)
        ops::tensor_gram(d, first + k * Layout::kSliceColumns, operand(k), kInstruction, k != 0,
                         lead, k < held);
#pragma unroll 1
      for (int k = held; k < steps; ++k) {
        auto& buffer = edges.swap[swap.stage()];
        buffer.acquire(swap.parity());
        ops::after_tensor_handoff();
        const auto a = column(job.input(at.owner, job.stripe.resident() + swap.stage()));
        ops::tensor_gram(d, a, operand(k), kInstruction, k != 0, lead, true);
        commit(buffer.free);
        swap.advance();
      }
      slice += steps;
    }
    if (batch.closes()) {
      commit(dst.ready);
      gram_slot.advance(batch.depth());
    }
  }

  //: A coefficient batch retires only after both 16-token steps of its final tile.
  __device__ void contract(int result, ops::SmemAddr rows, int width, bool add, Batch batch) {
    auto& slot = edges.packed[batch.stage(weight)];
    if (batch.opens()) {
      slot.acquire(weight.parity());
      ops::after_tensor_handoff();
    }
    const auto a = column(kPacked + batch.tile(weight) * kPanel / 2);
    const auto instruction = Instruction::bf16_mn(width, kRows);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const auto b = derivative(rows, k);
      ops::tensor_mma<0>(column(result), a + k * Layout::kStepColumns, b, instruction, uint4{},
                         add || k != 0, lead, 1);
    }
    if (batch.closes()) {
      commit(slot.free);
      weight.advance(batch.depth());
    }
  }

  __device__ void consume(const Item& at) {
    const auto& s = job.stripe;
    const bool first_panel =
        at.panel == (s.query ? 0 : (job.work.block + at.owner) * layout::kPanelsPerBlock);
    const int output = job.column(at.owner);
    int dst = output + at.term * job.family.output_step;
#pragma unroll
    for (int l = 0; l < kDepth; ++l) {
      if (job.target<kNarrow>(l)) {
        const int width = kNarrow ? Layout::kBlockDigits : job.family.levels[l].width;
        contract(dst, job.route(at.route.stage()) + expanded(l), width,
                 !first_panel || (!s.query && !at.first), job.coefficients<kDepth, kNarrow>(at, l));
        dst += width;
      }
    }
    if (s.value && at.last)
      contract(output + s.outputs - job.args.channels, job.vector(at.vector.stage()),
               job.args.channels, !first_panel,
               job.coefficients<kDepth, kNarrow>(at, kNarrow ? kDepth : s.level + s.targets));
  }

  __device__ void derivatives() {
    const auto& s = job.stripe;
    job.each([&](const Item& at) {
      if (kNarrow || s.targets) edges.route[at.route.stage()].converted.acquire(at.route.parity());
      if (s.value && at.last) edges.vectors[at.vector.stage()].acquire(at.vector.parity());
      consume(at);
      if (at.final_owner) {
        if ((kNarrow || s.targets) && (!s.query || at.last))
          commit(edges.route[at.route.stage()].converted.free);
        if (s.value && at.last) commit(edges.vectors[at.vector.stage()].free);
      }
    });
    commit(edges.output);
  }

  __device__ void scores() {
    const bool factors = kNarrow || job.stripe.targets;
    ops::mbar_wait_suspended(ops::smem_addr(&edges.owner_rows), 0);
    if (factors) ops::mbar_wait_suspended(ops::smem_addr(&edges.owner_vectors), 0);
    ops::after_tensor_handoff();
    const int skip = job.omitted<kDepth, kNarrow>();
    const int count = kDepth - (skip < kDepth);
    job.each([&](const Item& at) {
      if (at.first && factors) {
        edges.vectors[at.vector.stage()].acquire(at.vector.parity());
        dot(at);
        if (at.final_owner) commit(edges.vectors[at.vector.stage()].free);
      }
      if (count) {
        auto& route = edges.route[at.route.stage()].converted;
        route.acquire(at.route.parity());
        int slice = at.term * job.family.input_step;
#pragma unroll
        for (int i = 0; i < kDepth; ++i)
          if (i < count) gram(at, i + (i >= skip), slice, Batch{i, count, count > 1});
        if (at.final_owner && (!job.stripe.query || at.last)) commit(route.free);
      }
    });
    commit(edges.output);
  }
};

}  // namespace fsla::intra_backward::blackwell
