// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Producer arms selected by mode, saved residuals and stamp level (docs/specs/interface/descriptors.md).
#pragma once

#include <string>
#include <tuple>

#include "plan/produce/facts.h"
#include "plan/produce_layout.h"
#include "plan/rules.h"

namespace fsla::plan {

//: the key of `produce_kernel<Build, residues, decode, stamp>`
struct ProduceArm {
  int residues, decode, stamp;

  constexpr bool operator==(const ProduceArm&) const = default;

  constexpr bool operator<(const ProduceArm& o) const {
    return std::tie(residues, decode, stamp) < std::tie(o.residues, o.decode, o.stamp);
  }
};

using ProduceReach = Reach<ProduceArm, 4>;

//: Prefill descriptors cover both residue choices. Decode descriptors admit only zero residues.
constexpr ProduceReach produce_reach(const produce::Facts& d) {
  ProduceReach r;
  fork(
      eq(produce::Reader::mode(d), kProduceDecode),
      [&] {
        fork(
            eq(produce::Reader::stamp(d), 0), [&] { r.arm({0, 1, 0}); }, [&] { r.arm({0, 1, 1}); });
      },
      [&] {
        fork(
            eq(produce::Reader::residues(d), 0), [&] { r.arm({0, 0, 0}); },
            [&] { r.arm({1, 0, 0}); });
      });
  return r;
}

constexpr ProduceArm produce_arm(const produce::Facts& d) { return produce_reach(d).one(); }

inline std::string produce_facts_read(const produce::Facts& d) {
  using Reader = produce::Reader;
  auto at = [](Interval v) {
    return v.point() ? std::to_string(v.lo) : std::to_string(v.lo) + ".." + std::to_string(v.hi);
  };
  return "levels=" + at(Reader::levels(d)) + " read_terms=" + at(Reader::read_terms(d))
         + " d_v=" + at(Reader::d_v(d)) + " mode=" + at(Reader::mode(d))
         + " residues=" + at(Reader::residues(d)) + " stamp=" + at(Reader::stamp(d));
}

}  // namespace fsla::plan
