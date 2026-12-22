// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE PRODUCER'S MATCHER (docs/specs/interface/descriptors.md): its arm's `lo` from the profile a call's descriptor is of, the
// forward's (hardware/kernels/produce) without the lo plane and the backward profile's (hardware/kernels/produce_backward),
// whose training forward writes it, and its form from the forward descriptor's mode, a decode call's or every other
// call's (docs/specs/kernels/producer.md#decode-mode); every other fact the producer reads is run time.
#pragma once

#include <string>
#include <tuple>

#include "plan/produce/facts.h"
#include "plan/produce_backward/facts.h"
#include "plan/produce_layout.h"
#include "plan/rules.h"

namespace fsla::plan {

//: the key of `produce_kernel<Build, residues, decode>`
struct ProduceArm {
  int residues, decode;

  constexpr bool operator==(const ProduceArm&) const = default;

  constexpr bool operator<(const ProduceArm& o) const {
    return std::tie(residues, decode) < std::tie(o.residues, o.decode);
  }
};

using ProduceReach = Reach<ProduceArm, 2>;

constexpr ProduceReach produce_reach(const produce::Facts& d) {
  ProduceReach r;
  fork(
      eq(produce::Reader::mode(d), kProduceDecode), [&] { r.arm({0, 1}); }, [&] { r.arm({0, 0}); });
  return r;
}

constexpr ProduceReach produce_reach(const produce_backward::Facts&) {
  ProduceReach r;
  r.arm({1, 0});
  return r;
}

template <typename Facts>
constexpr ProduceArm produce_arm(const Facts& d) {
  return produce_reach(d).one();
}

template <typename Reader, typename Facts>
std::string produce_facts_read(const Facts& d) {
  auto at = [](Interval v) {
    return v.point() ? std::to_string(v.lo) : std::to_string(v.lo) + ".." + std::to_string(v.hi);
  };
  return "levels=" + at(Reader::levels(d)) + " read_terms=" + at(Reader::read_terms(d))
         + " d_v=" + at(Reader::d_v(d));
}

}  // namespace fsla::plan
