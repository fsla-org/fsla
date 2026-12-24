// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The produce_decode key and its reach over a validated descriptor.
#pragma once

#include "plan/produce_decode/facts.h"
#include "plan/rules.h"

namespace fsla::plan {

struct ProduceDecodeArm {
  int stamp;
  constexpr bool operator==(const ProduceDecodeArm&) const = default;

  constexpr bool operator<(const ProduceDecodeArm& o) const { return stamp < o.stamp; }
};

using ProduceDecodeReach = Reach<ProduceDecodeArm, 2>;

constexpr ProduceDecodeReach produce_decode_reach(const produce_decode::Facts& d) {
  ProduceDecodeReach r;
  fork(eq(produce_decode::Reader::stamp(d), 0), [&] { r.arm({0}); }, [&] { r.arm({1}); });
  return r;
}

constexpr ProduceDecodeArm produce_decode_arm(const produce_decode::Facts& d) {
  return produce_decode_reach(d).one();
}

}  // namespace fsla::plan
