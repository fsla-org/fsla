// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE SEGMENTS OF A CALL (docs/specs/interface/segments.md): how a long prefill is cut into op calls, head blocks of token steps, from its length, its batch and write heads, a policy's maxima and a window. Pure, constexpr, no device.
#pragma once

#include <cstdint>

#include "plan/carry_plan.h"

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

  constexpr bool fits(std::int64_t limit) const {
    return workspace > 0 && inputs <= limit - workspace;
  }
};

struct StepPolicy {
  std::int64_t tokens, heads;
};

struct StepShape {
  CarryShape carry;
  std::int64_t heads, channels;

  //: Per write head, including all read terms. Only routing data rounds up to 64 rows.
  constexpr StepBytes bytes(std::int64_t count, std::int64_t tokens) const {
    const auto workspace = carry.workspace(count, tokens);
    const auto rows = (tokens + 63) / 64 * 64;
    const auto routes = (carry.read_terms + 1) * (rows * carry.digits + tokens * carry.levels * 4);
    //: A single read level aliases its scale. Only products need additional storage.
    const auto products = 1 + carry.read_terms * (carry.levels > 1);
    const auto factors = tokens * 4 * products;
    const auto per_head = routes + factors + carry.mask_bytes(tokens) + tokens * channels * 2;
    if (!workspace || count > (std::numeric_limits<std::int64_t>::max() - workspace) / per_head)
      return {};
    return {workspace, count * per_head};
  }

  //: First maximize whole windows at full width. Only a single window may split the heads.
  constexpr StepPolicy policy(std::int64_t limit, int window) const {
    const bool whole = bytes(heads, window).fits(limit);
    std::int64_t lo = 0;
    std::int64_t hi = whole ? std::numeric_limits<std::int32_t>::max() / window : heads;
    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2 + 1;
      const auto trial = whole ? bytes(heads, mid * window) : bytes(mid, window);
      if (trial.fits(limit))
        lo = mid;
      else
        hi = mid - 1;
    }
    if (!lo) return {};
    return whole ? StepPolicy{lo * window, kNoMaximum} : StepPolicy{window, lo};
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
