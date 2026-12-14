// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE SEGMENTS OF A CALL (docs/specs/interface/segments.md): how a long prefill is cut into op calls, head blocks of token steps, from its length, its batch and write heads, a policy's maxima and a window. Pure, constexpr, no device.
#pragma once

#include <cstdint>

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
  if (max_heads != kNoMaximum && max_heads < batch * heads) {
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
  p.steps = (length + p.tokens - 1) / p.tokens;
  return p;
}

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
