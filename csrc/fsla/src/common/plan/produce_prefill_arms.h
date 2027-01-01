// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The produce_prefill key and its reach over a validated descriptor.
#pragma once

#include "plan/produce_prefill/facts.h"
#include "plan/rules.h"

namespace fsla::plan {

struct ProducePrefillArm {
  int save_for_backward;
  constexpr bool operator==(const ProducePrefillArm&) const = default;

  constexpr bool operator<(const ProducePrefillArm& o) const {
    return save_for_backward < o.save_for_backward;
  }
};

using ProducePrefillReach = Reach<ProducePrefillArm, 2>;

constexpr ProducePrefillReach produce_prefill_reach(const produce_prefill::Facts& d) {
  ProducePrefillReach r;
  fork(
      eq(produce_prefill::Reader::save_for_backward(d), 0), [&] { r.arm({0}); },
      [&] { r.arm({1}); });
  return r;
}

constexpr ProducePrefillArm produce_prefill_arm(const produce_prefill::Facts& d) {
  return produce_prefill_reach(d).one();
}

}  // namespace fsla::plan
