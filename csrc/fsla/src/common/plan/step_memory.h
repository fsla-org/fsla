// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Native storage and launch geometry for one prefill step.
#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <limits>

#include "plan/carry_plan.h"
#include "plan/intra_layout.h"
#include "plan/prefill_arms.h"
#include "plan/produce_layout.h"

namespace fsla::plan {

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
  //: One intra CTA processes two read blocks for one writer.
  static constexpr int kIntraTokens = 2 * IntraLayout::kReadBlock;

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

}  // namespace fsla::plan
