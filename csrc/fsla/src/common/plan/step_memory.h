// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Native storage and launch geometry for one prefill step.
#pragma once

#include <algorithm>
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
  std::int64_t channels, hidden, gains;

  //: The layer requests whole tiles for the entire step, including the workspace's mask words.
  //: A zero workspace denotes a candidate outside the launch or storage limits.
  template <class Widths>
  constexpr StepBytes bytes(std::int64_t count, std::int64_t length, const Widths& widths) const {
    if (length < 1 || length > std::numeric_limits<std::int32_t>::max()) return {};
    const auto tokens = ProduceLayout::tiled_tokens(length);
    //: The term row bound also bounds descriptor planes (at least 64 rows per plane)
    //: and producer CTAs (at most the larger of the writer count and the SM count).
    if (!token_rows_fit(count, tokens * carry.read_terms)
        || !launch(width_bits(widths)).grid_fits(count)
        || !ProduceLayout::hidden_stride_fits(length, hidden)
        || !ProduceLayout::planes_fit(count, carry.read_terms, tokens,
                                      *std::max_element(widths.begin(), widths.end()), channels,
                                      gains))
      return {};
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

  constexpr CarryCall launch(std::int64_t total_bits) const {
    CarryCall call{};
    call.arm = {static_cast<int>(carry.levels), CarryBlock::share(channels), 0, 0};
    call.channels = static_cast<int>(channels);
    call.total_bits = static_cast<int>(total_bits);
    return call;
  }

  //: THE FILL BOUND: the write heads a block holds for the carry's grid to reach one CTA an SM
  constexpr std::int64_t fill_heads(std::int64_t total_bits, std::int64_t sms) const {
    const auto ctas = launch(total_bits).blocks_per_writer();
    return (sms + ctas - 1) / ctas;
  }
};

}  // namespace fsla::plan
