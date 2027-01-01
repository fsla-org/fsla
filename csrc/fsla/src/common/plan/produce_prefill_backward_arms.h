// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>

#include "plan/produce_prefill_backward/facts.h"

namespace fsla::plan {

struct ProducerBackwardCall {
  std::int64_t heads, terms, hidden, channels, batch_terms, levels, tokens, logical, edges;
  std::array<std::int64_t, 4> widths;
  std::array<bool, 3> solves;
  bool tied;
};

constexpr ProducerBackwardCall producer_backward_call(const produce_prefill_backward::Facts& d) {
  using R = produce_prefill_backward::Reader;
  return {
      R::write_heads(d).lo,
      R::read_terms(d).lo,
      R::hidden(d).lo,
      R::d_v(d).lo,
      R::batch_terms(d).lo,
      R::levels(d).lo,
      R::tokens(d).lo,
      R::logical_tokens(d).lo,
      R::edges(d).lo,
      {R::width_1(d).lo, R::width_2(d).lo, R::width_3(d).lo, R::width_4(d).lo},
      {R::solve_softmax(d).lo != 0, R::solve_entmax_15(d).lo != 0, R::solve_entmax_2(d).lo != 0},
      R::copy_tied(d).lo != 0};
}

}  // namespace fsla::plan
