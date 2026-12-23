// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Physical head blocks and token steps for a prefill strategy (docs/specs/interface/segments.md).
#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <limits>

#include "plan/carry_plan.h"
#include "plan/prefill_arms.h"
#include "plan/produce_layout.h"

namespace fsla::plan {

//: FIXED by the entries' contract, no card's fact: a maximum is a token or a write head or more, so 0 is the one that is no limit
inline constexpr std::int64_t kNoMaximum = 0;

//: IN EACH HEAD BLOCK of `sequences` whole sequences, or of `heads` write heads of one sequence (`sequences == 1`), `steps` op calls of `tokens` tokens each, the last holding the rest; `steps == 0`: the call has no plan
struct SegmentPlan {
  std::int64_t steps;
  std::int64_t tokens;
  std::int64_t sequences;
  std::int64_t heads;
};

//: THE PLAN of `length` tokens of `batch` sequences of `heads` write heads under `max_tokens` a step and `max_heads` write heads a step, on a card of `window` tokens. Heads: whole sequences a block where the maximum holds one sequence's write heads, else a range of one sequence's. Tokens: one step where the call fits, else the most whole windows under the maximum; no plan where a split is needed and the maximum is under a window
constexpr SegmentPlan segment_plan(std::int64_t length, std::int64_t max_tokens,
                                   std::int64_t max_heads, std::int64_t batch, std::int64_t heads,
                                   int window) {
  SegmentPlan p{1, length, batch, heads};
  if (max_heads != kNoMaximum && max_heads / heads < batch) {
    if (max_heads >= heads) {
      p.sequences = max_heads / heads;
    } else {
      p.sequences = 1;
      p.heads = max_heads;
    }
  }
  if (max_tokens == kNoMaximum || length <= max_tokens) return p;
  p.tokens = max_tokens / window * window;
  if (p.tokens == 0) return {0, 0, 0, 0};
  p.steps = 1 + (length - 1) / p.tokens;
  return p;
}

struct StepBytes {
  std::int64_t workspace, inputs;
};

//: The log2 of each width, summed; the widths are powers of two (`carry_shape` refuses the rest)
template <class Widths>
constexpr std::int64_t width_bits(const Widths& widths) {
  std::int64_t bits = 0;
  for (auto width : widths) bits += std::countr_zero(static_cast<std::uint64_t>(width));
  return bits;
}

struct StepShape {
  CarryShape carry;
  std::int64_t channels;

  //: The layer requests whole tiles for the entire step, including the workspace's mask words.
  constexpr StepBytes bytes(std::int64_t count, std::int64_t length) const {
    if (length < 1 || length > std::numeric_limits<std::int32_t>::max()) return {};
    const auto tokens = ProduceLayout::tiled_tokens(length);
    if (tokens > std::numeric_limits<std::int32_t>::max()) return {};
    const auto workspace = carry.workspace(count, tokens);
    const auto routes = (carry.read_terms + 1) * tokens * (carry.digits + carry.levels * 4);
    //: A single read level aliases its scale. Only products need additional storage.
    const auto products = 1 + carry.read_terms * (carry.levels > 1);
    const auto factors = tokens * 4 * products;
    const auto per_head = routes + factors + carry.mask_bytes(tokens) + tokens * channels * 2;
    if (!workspace || count > (std::numeric_limits<std::int64_t>::max() - workspace) / per_head)
      return {};
    return {workspace, count * per_head};
  }

  //: THE CARRY'S CTAs A WRITE HEAD: the carry's launch grid is the write heads times this (`CarryCall::blocks_per_writer`); the arm's share is the narrow one up to its width and the wide one above (`carry_reach`'s ladder over the value width)
  constexpr std::int64_t ctas_per_head(std::int64_t total_bits) const {
    CarryCall call{};
    call.arm = {static_cast<int>(carry.levels),
                channels <= CarryLayout::kNarrow ? CarryLayout::kNarrow : CarryLayout::kWide, 0, 0};
    call.channels = static_cast<int>(channels);
    call.total_bits = static_cast<int>(total_bits);
    return call.blocks_per_writer();
  }

  //: THE FILL BOUND: the write heads a block holds for the carry's grid to reach one CTA an SM
  constexpr std::int64_t fill_heads(std::int64_t total_bits, std::int64_t sms) const {
    const auto ctas = ctas_per_head(total_bits);
    return (sms + ctas - 1) / ctas;
  }
};

namespace segments_proof {

constexpr bool same(SegmentPlan p, std::int64_t steps, std::int64_t tokens, std::int64_t sequences,
                    std::int64_t heads) {
  return p.steps == steps && p.tokens == tokens && p.sequences == sequences && p.heads == heads;
}

static_assert(same(segment_plan(300, kNoMaximum, kNoMaximum, 2, 8, 1024), 1, 300, 2, 8),
              "no limit: one step of every head");
static_assert(same(segment_plan(300, 500, kNoMaximum, 2, 8, 1024), 1, 300, 2, 8),
              "a call that fits is one step");
static_assert(same(segment_plan(10000, 4000, kNoMaximum, 2, 8, 1024), 4, 3072, 2, 8),
              "the most whole windows a step");
static_assert(same(segment_plan(2049, 2048, kNoMaximum, 2, 8, 1024), 2, 2048, 2, 8),
              "the last step holds the rest");
static_assert(segment_plan(10000, 500, kNoMaximum, 2, 8, 1024).steps == 0,
              "under a window: no plan");
static_assert(segment_plan(800, 500, kNoMaximum, 2, 8, 1024).steps == 0, "under a window: no plan");
static_assert(same(segment_plan(300, kNoMaximum, 32, 4, 8, 1024), 1, 300, 4, 8),
              "a maximum of every write head: one block");
static_assert(same(segment_plan(300, kNoMaximum, 20, 4, 8, 1024), 1, 300, 2, 8),
              "whole sequences a block where the maximum holds a sequence's write heads");
static_assert(same(segment_plan(300, kNoMaximum, 8, 4, 8, 1024), 1, 300, 1, 8),
              "a sequence a block");
static_assert(same(segment_plan(300, kNoMaximum, 3, 4, 8, 1024), 1, 300, 1, 3),
              "a range of one sequence's write heads under one sequence's");
static_assert(same(segment_plan(10000, 4000, 3, 2, 8, 1024), 4, 3072, 1, 3),
              "the two axes: head blocks, and token steps within each");
static_assert(segment_plan(10000, 500, 3, 2, 8, 1024).steps == 0,
              "the head axis lifts no token refusal");

}  // namespace segments_proof

}  // namespace fsla::plan
