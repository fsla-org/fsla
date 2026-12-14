// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE ARM GENERATOR'S VIEW OF A MATCHER (docs/specs/interface/descriptors.md): for each matcher the build holds, the kernel
// registries whose descriptors it reads, its arm and the arm's key, and its arm half over a context. One generator
// (`arms_gen.cpp`) serves every matcher through it; a kernel's implementation brings its own (`<kernel>/<family>/`).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <tuple>

#include "plan/produce/contract.h"
#include "plan/produce_arms.h"
#include "plan/produce_backward/contract.h"

namespace fsla::plan {

//: THE MATCHERS, a tag each: its name (`bazel/arms.bzl`'s CONTRACT_FAMILIES) and the registry kernels whose descriptors it reads
namespace family {

struct Produce {
  static constexpr std::string_view name = "produce";
  using Kernels = std::tuple<produce::Kernel, produce_backward::Kernel>;
};

}  // namespace family

//: a family `F`: its `Facts`, `Arm`, `Reach`, key, matcher's `reach` and `arm`, `read` and `launch_reflects`
template <typename F>
struct ArmFamily;

//: THE PRODUCER: its forward profile's descriptors and its backward profile's, each a `Facts` of its own
template <>
struct ArmFamily<family::Produce> {
  using Arm = ProduceArm;
  using Reach = ProduceReach;

  static constexpr std::array<const char*, 1> fields = {"lo"};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/produce_arms.h";

  static constexpr std::array<int, 1> key(const Arm& a) { return {a.lo}; }

  template <typename Facts>
  static constexpr Reach reach(const Facts& d) {
    return produce_reach(d);
  }

  template <typename Facts>
  static constexpr Arm arm(const Facts& d) {
    return produce_arm(d);
  }

  template <typename Facts>
  static std::string read(const Facts& d) {
    return produce_facts_read<typename Facts::Read>(d);
  }

  //: the producer's launch is its op's (`produce.cu`), not the planner's: no launch function here to hold the point to
  template <typename Facts>
  static bool launch_reflects(const Facts&) {
    return true;
  }
};

}  // namespace fsla::plan
