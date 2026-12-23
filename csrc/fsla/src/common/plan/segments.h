// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE SEGMENTS OF A CALL (docs/specs/interface/segments.md): how a long prefill is cut into op calls, head blocks of token steps, from its length, its batch and write heads, a policy's maxima and a window, and under a memory limit heads first, down to the block that fills the card. Pure, constexpr, no device.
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

  constexpr bool fits(std::int64_t limit) const {
    return workspace > 0 && inputs <= limit - workspace;
  }
};

//: `tokens` and `heads` a step may hold, each `kNoMaximum` where unlimited; `served` false where no step fits
struct StepPolicy {
  std::int64_t tokens, heads;
  bool served;
};

//: THE CALL'S CUT FACTS beside its shape: the sequences, the sum of the aligned widths' log2 (the state's leaf bits) and the card's SM count
struct HeadCut {
  std::int64_t batch, total_bits, sms;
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
  std::int64_t heads, channels;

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
  constexpr std::int64_t fill_heads(const HeadCut& cut) const {
    const auto ctas = ctas_per_head(cut.total_bits);
    return (cut.sms + ctas - 1) / ctas;
  }

  //: THE CUTS BY HEADS, coarse to fine: whole sequences from every one to one, then a range of one sequence's write heads from one fewer than its all to one. `blocks(cut)` of them; `block(i, cut)` write heads in the i-th
  constexpr std::int64_t blocks(const HeadCut& cut) const {
    return cut.batch + heads / cut.batch - 1;
  }

  constexpr std::int64_t block(std::int64_t i, const HeadCut& cut) const {
    const auto per_sequence = heads / cut.batch;
    return i < cut.batch ? (cut.batch - i) * per_sequence : per_sequence - (i - cut.batch + 1);
  }

  //: The first cut whose step of `tokens` fits `limit`, `blocks(cut)` where none does. Bytes grow with the block, so the cuts that fit are a suffix.
  constexpr std::int64_t first_fit(std::int64_t tokens, std::int64_t limit,
                                   const HeadCut& cut) const {
    std::int64_t lo = 0, hi = blocks(cut);
    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2;
      if (bytes(block(mid, cut), tokens).fits(limit))
        hi = mid;
      else
        lo = mid + 1;
    }
    return lo;
  }

  //: The finest cut that still fills the card; the coarsest (every head) where no cut does
  constexpr std::int64_t last_filling(const HeadCut& cut) const {
    const auto fill = fill_heads(cut);
    std::int64_t lo = 0, hi = blocks(cut) - 1;
    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2 + 1;
      if (block(mid, cut) >= fill)
        lo = mid;
      else
        hi = mid - 1;
    }
    return lo;
  }

  //: The most whole windows of `count` write heads that fit `limit`, 0 where one does not.
  constexpr std::int64_t windows_that_fit(std::int64_t count, std::int64_t limit,
                                          int window) const {
    std::int64_t lo = 0, hi = std::numeric_limits<std::int32_t>::max() / window;
    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2 + 1;
      if (bytes(count, mid * window).fits(limit))
        lo = mid;
      else
        hi = mid - 1;
    }
    return lo;
  }

  constexpr std::int64_t heads_of(std::int64_t count) const {
    return count == heads ? kNoMaximum : count;
  }

  //: HEADS FIRST: the call of `length` tokens as one step where it fits; else the largest head block of the whole length that fits and still fills the card; else the smallest block that fills it, in the most whole windows that fit; only where one window of that does not fit, the largest block that fits one window. Unserved where the shorter of the sequence and one window of one write head does not fit.
  constexpr StepPolicy policy(std::int64_t limit, int window, std::int64_t length,
                              const HeadCut& cut) const {
    const auto whole = first_fit(length, limit, cut);
    if (whole == 0) return {kNoMaximum, kNoMaximum, true};
    const auto filling = last_filling(cut);
    if (whole <= filling) return {kNoMaximum, heads_of(block(whole, cut)), true};
    if (const auto windows = windows_that_fit(block(filling, cut), limit, window))
      return {windows * window, heads_of(block(filling, cut)), true};
    //: Below one window a smaller head block can still serve the whole sequence.
    const auto finest = length < window ? whole : first_fit(window, limit, cut);
    if (finest == blocks(cut)) return {0, 0, false};
    return {length < window ? kNoMaximum : window, heads_of(block(finest, cut)), true};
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
