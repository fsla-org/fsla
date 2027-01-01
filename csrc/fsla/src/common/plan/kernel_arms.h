// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE ARM GENERATOR'S VIEW OF A MATCHER (docs/specs/interface/descriptors.md): for each matcher the build holds, the kernel
// registries whose descriptors it reads, its arm and the arm's key, and its arm half over a context. One generator
// (`arms_gen.cpp`) serves every matcher through it; a kernel's implementation brings its own (`<kernel>/<family>/`).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <tuple>

#include "plan/decode/contract.h"
#include "plan/decode_arms.h"
#include "plan/planner.h"
#include "plan/prefill/contract.h"
#include "plan/prefill_backward/contract.h"
#include "plan/prefill_backward_arms.h"
#include "plan/produce_prefill_backward/contract.h"
#include "plan/prefill_arms.h"
#include "plan/carry_backward_arms.h"
#include "plan/produce_decode/contract.h"
#include "plan/produce_decode_arms.h"
#include "plan/produce_prefill/contract.h"
#include "plan/produce_prefill_arms.h"

namespace fsla::plan {

//: THE MATCHERS, a tag each: its name (`bazel/arms.bzl`'s CONTRACT_FAMILIES) and the registry kernels whose descriptors it reads
namespace family {

struct Carry {
  static constexpr std::string_view name = "carry";
  using Kernels = std::tuple<prefill::Kernel>;
};

struct CarryPlan {
  static constexpr std::string_view name = "carry_plan";
  using Kernels = std::tuple<prefill::Kernel>;
};

struct Intra {
  static constexpr std::string_view name = "intra";
  using Kernels = std::tuple<prefill::Kernel>;
};

struct Readout {
  static constexpr std::string_view name = "readout";
  using Kernels = std::tuple<prefill::Kernel>;
};

struct Decode {
  static constexpr std::string_view name = "decode";
  using Kernels = std::tuple<decode::Kernel>;
};

struct ProduceDecode {
  static constexpr std::string_view name = "produce_decode";
  using Kernels = std::tuple<produce_decode::Kernel>;
};

struct ProducePrefill {
  static constexpr std::string_view name = "produce_prefill";
  using Kernels = std::tuple<produce_prefill::Kernel>;
};

struct CarryBackwardPlan {
  static constexpr std::string_view name = "carry_backward_plan";
  using Kernels = std::tuple<prefill_backward::Kernel>;
};

struct CarryBackwardRead {
  static constexpr std::string_view name = "carry_backward_read";
  using Kernels = std::tuple<prefill_backward::Kernel>;
};

struct CarryBackwardWrite {
  static constexpr std::string_view name = "carry_backward_write";
  using Kernels = std::tuple<prefill_backward::Kernel>;
};

struct IntraBackward {
  static constexpr std::string_view name = "intra_backward";
  using Kernels = std::tuple<prefill_backward::Kernel>;
};

struct ProducePrefillBackward {
  static constexpr std::string_view name = "produce_prefill_backward";
  using Kernels = std::tuple<produce_prefill_backward::Kernel>;
};

struct ReadoutBackward {
  static constexpr std::string_view name = "readout_backward";
  using Kernels = std::tuple<prefill_backward::Kernel>;
};

}  // namespace family

//: a family `F`: its `Facts`, `Arm`, `Reach`, key, matcher's `reach` and `arm`, `read` and `launch_reflects`
template <typename F>
struct ArmFamily;

//: Both halves of the prefill handoff derive exactly the same tile envelope from a descriptor.
template <bool Planner>
struct CarryMatcher {
  using Arm = CarryArm;
  using Reach = CarryReach;
  using Facts = prefill::Facts;
  using Read = prefill::Reader;

  static constexpr std::array<const char*, 4> fields = {"levels", "share", "window", "stamp"};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/prefill_arms.h";

  static constexpr std::array<int, 4> key(const Arm& a) {
    return {a.levels, a.share, a.window, a.stamp};
  }

  static constexpr Reach reach(const Facts& d) { return carry_reach<Planner>(d); }

  static constexpr Arm arm(const Facts& d) { return reach(d).one(); }

  static std::string read(const Facts& d) {
    return "levels=" + spell_interval(Read::levels(d)) + " d_v=" + spell_interval(Read::d_v(d))
           + " stamp=" + spell_interval(Read::stamp(d));
  }

  static bool launch_reflects(const Facts& d) {
    const auto a = arm(d);
    const int share = CarryBlock::share(Read::d_v(d).lo);
    return a.levels == Read::levels(d).lo && a.share == share
           && a.stamp == (Planner ? Read::stamp(d).lo : 0) && a.window == prefill_window(d)
           && CarryBlock::kRequiredBytes <= Read::smem_per_cta_optin(d).lo;
  }
};

template <>
struct ArmFamily<family::Carry> : CarryMatcher<false> {};

template <>
struct ArmFamily<family::CarryPlan> : CarryMatcher<true> {};

//: THE INTRA: its arm is the stored value width, the depth and the widest level's digits at the prefill's window
template <>
struct ArmFamily<family::Intra> {
  using Arm = IntraArm;
  using Reach = IntraReach;
  using Facts = prefill::Facts;
  using Read = prefill::Reader;

  static constexpr std::array<const char*, 5> fields = {"channels", "depth", "widest", "window",
                                                        "stamp"};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/prefill_arms.h";

  static constexpr std::array<int, 5> key(const Arm& a) {
    return {a.channels, a.depth, a.widest, a.window, a.stamp};
  }

  static constexpr Reach reach(const Facts& d) { return intra_reach(d); }

  static constexpr Arm arm(const Facts& d) { return intra_arm(d); }

  static std::string read(const Facts& d) {
    return "d_v=" + spell_interval(Read::d_v(d)) + " width_bits="
           + spell_interval(Read::width_bits_1(d)) + "," + spell_interval(Read::width_bits_2(d))
           + "," + spell_interval(Read::width_bits_3(d)) + ","
           + spell_interval(Read::width_bits_4(d)) + " stamp=" + spell_interval(Read::stamp(d));
  }

  static bool launch_reflects(const Facts& d) {
    const int group = kIntraWidths[0];
    const int channels = static_cast<int>((Read::d_v(d).lo + group - 1) / group) * group;
    int depth = 0, digits = 0;
    for (const auto& bits : {Read::width_bits_1(d), Read::width_bits_2(d), Read::width_bits_3(d),
                             Read::width_bits_4(d)}) {
      depth += bits.lo > 0;
      digits = std::max(digits, bits.lo > 0 ? 1 << bits.lo : 0);
    }
    return arm(d) == IntraArm{channels, depth, digits, prefill_window(d), 0};
  }
};

template <>
struct ArmFamily<family::Readout> {
  using Arm = ReadoutArm;
  using Reach = ReadoutReach;
  using Facts = prefill::Facts;

  static constexpr std::array<const char*, 1> fields = {"stamp"};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/prefill_arms.h";

  static constexpr std::array<int, 1> key(const Arm& a) { return {a.stamp}; }

  static constexpr Reach reach(const Facts& d) { return readout_reach(d); }

  static constexpr Arm arm(const Facts& d) { return readout_arm(d); }

  static std::string read(const Facts& d) {
    return "stamp=" + spell_interval(prefill::Reader::stamp(d));
  }

  static bool launch_reflects(const Facts& d) { return readout_call(d).arm == ReadoutArm{0}; }
};

//: THE DECODE STEP: its arm is the stored value width, depth and stamp level
template <>
struct ArmFamily<family::Decode> {
  using Arm = DecodeArm;
  using Reach = DecodeReach;
  using Facts = decode::Facts;
  using Read = decode::Reader;

  static constexpr std::array<const char*, 3> fields = {"channels", "depth", "stamp"};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/decode_arms.h";

  static constexpr std::array<int, 3> key(const Arm& a) { return {a.channels, a.depth, a.stamp}; }

  static constexpr Reach reach(const Facts& d) { return decode_reach(d); }

  static constexpr Arm arm(const Facts& d) { return decode_arm(d); }

  static std::string read(const Facts& d) {
    return "levels=" + spell_interval(Read::levels(d)) + " d_v=" + spell_interval(Read::d_v(d))
           + " stamp=" + spell_interval(Read::stamp(d));
  }

  static bool launch_reflects(const Facts& d) {
    const int group = kDecodeWidths[0];
    const int channels = static_cast<int>((Read::d_v(d).lo + group - 1) / group) * group;
    return arm(d)
           == DecodeArm{channels, static_cast<int>(Read::levels(d).lo),
                        static_cast<int>(Read::stamp(d).lo)};
  }
};

template <>
struct ArmFamily<family::ProduceDecode> {
  using Facts = produce_decode::Facts;
  using Arm = ProduceDecodeArm;
  using Reach = ProduceDecodeReach;
  static constexpr std::array<const char*, 1> fields = {"stamp"};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/produce_decode_arms.h";

  static constexpr std::array<int, 1> key(const Arm& a) { return {a.stamp}; }

  static constexpr Reach reach(const Facts& d) { return produce_decode_reach(d); }

  static constexpr Arm arm(const Facts& d) { return produce_decode_arm(d); }

  static std::string read(const Facts& d) {
    return "stamp=" + spell_interval(produce_decode::Reader::stamp(d));
  }

  static bool launch_reflects(const Facts& d) {
    return arm(d).stamp == produce_decode::Reader::stamp(d).lo;
  }
};

template <>
struct ArmFamily<family::ProducePrefill> {
  using Facts = produce_prefill::Facts;
  using Arm = ProducePrefillArm;
  using Reach = ProducePrefillReach;
  static constexpr std::array<const char*, 1> fields = {"save_for_backward"};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/produce_prefill_arms.h";

  static constexpr std::array<int, 1> key(const Arm& a) { return {a.save_for_backward}; }

  static constexpr Reach reach(const Facts& d) { return produce_prefill_reach(d); }

  static constexpr Arm arm(const Facts& d) { return produce_prefill_arm(d); }

  static std::string read(const Facts& d) {
    return "save_for_backward=" + spell_interval(produce_prefill::Reader::save_for_backward(d));
  }

  static bool launch_reflects(const Facts& d) {
    return arm(d).save_for_backward == produce_prefill::Reader::save_for_backward(d).lo;
  }
};

//: An owed entry has no compiled key. The arm generator must report a coverage gap if
//: a descriptor starts serving this entry before its owner supplies the numerical matcher.
template <typename K>
struct OwedMatcher {
  using Facts = typename K::Descriptor;
  using Arm = std::array<int, 0>;
  using Reach = fsla::plan::Reach<Arm, 1>;
  static constexpr std::array<const char*, 0> fields{};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/kernel_arms.h";

  static constexpr Arm key(const Arm& a) { return a; }

  static constexpr Reach reach(const Facts&) {
    Reach result;
    result.hole();
    return result;
  }

  static constexpr Arm arm(const Facts& d) { return reach(d).one(); }

  static std::string read(const Facts& d) { return spell<K>(d); }

  static bool launch_reflects(const Facts&) { return false; }
};

struct BackwardCarryMatcher {
  using Facts = prefill_backward::Facts;
  using Read = prefill_backward::Reader;
  using Arm = BackwardCarryArm;
  using Reach = BackwardCarryReach;
  static constexpr std::array<const char*, 3> fields = {"levels", "share", "window"};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/carry_backward_arms.h";

  static constexpr Arm key(Arm a) { return a; }

  static constexpr Reach reach(const Facts& d) { return backward_carry_reach(d); }

  static constexpr Arm arm(const Facts& d) { return reach(d).one(); }

  static std::string read(const Facts& d) {
    return "levels=" + spell_interval(Read::levels(d)) + " d_v=" + spell_interval(Read::d_v(d));
  }

  static bool launch_reflects(const Facts& d) {
    const auto key = arm(d);
    return key[0] == Read::levels(d).lo && key[1] == CarryBlock::share(Read::d_v(d).lo)
           && key[2] == carry_window<Read, CarryBlock::Teams>(d);
  }
};

template <>
struct ArmFamily<family::CarryBackwardPlan> : BackwardCarryMatcher {};

template <>
struct ArmFamily<family::CarryBackwardRead> : BackwardCarryMatcher {};

template <>
struct ArmFamily<family::CarryBackwardWrite> : BackwardCarryMatcher {};

template <>
struct ArmFamily<family::IntraBackward> {
  using Arm = PullbackArm;
  using Reach = PullbackReach;
  using Facts = prefill_backward::Facts;
  using Read = prefill_backward::Reader;
  static constexpr std::array<const char*, 3> fields = {"depth", "widest", "channels"};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/prefill_backward_arms.h";

  static constexpr Arm key(const Arm& a) { return a; }

  static constexpr Reach reach(const Facts& d) { return pullback_reach(d); }

  static constexpr Arm arm(const Facts& d) { return reach(d).one(); }

  static std::string read(const Facts& d) { return spell<prefill_backward::Kernel>(d); }

  static bool launch_reflects(const Facts& d) {
    const auto call = pullback_call(d);
    const auto& s = call.shape;
    const int width = *std::max_element(s.widths, s.widths + s.levels);
    return call.arm == Arm{s.levels, width, intra_backward::rounded(s.channels, kIntraWidths[0])};
  }
};

template <>
struct ArmFamily<family::ProducePrefillBackward> {
  using Facts = produce_prefill_backward::Facts;
  using Read = produce_prefill_backward::Reader;
  using Arm = std::array<int, 1>;
  using Reach = fsla::plan::Reach<Arm, 5>;
  static constexpr std::array<const char*, 1> fields = {"width"};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/kernel_arms.h";
  static constexpr int widths[] = {16, 32, 64, 128, 256};

  static constexpr Arm key(const Arm& a) { return a; }

  static constexpr Reach reach(const Facts& d) {
    Reach out;
    for (const auto& width :
         {Read::width_1(d), Read::width_2(d), Read::width_3(d), Read::width_4(d)})
      if (width.hi)
        ladder(
            width, 1, widths, std::size(widths), [&] { out.hole(); },
            [&](std::size_t i) { out.arm({widths[i]}); });
    return out;
  }

  //: A call can use one arm per distinct physical width. The sampled
  //: representative is its first level, and the reflection checks them all.
  static constexpr Arm arm(const Facts& d) { return reach(d).arms.arms[0]; }

  static std::string read(const Facts& d) { return spell<produce_prefill_backward::Kernel>(d); }

  static constexpr bool launch_reflects(const Facts& d) {
    const auto actual = reach(d);
    for (const auto& interval :
         {Read::width_1(d), Read::width_2(d), Read::width_3(d), Read::width_4(d)}) {
      if (!interval.lo) continue;
      int width = widths[0];
      while (width < interval.lo) width *= 2;
      const auto end = actual.arms.arms + actual.arms.size();
      if (std::find(actual.arms.arms, end, Arm{width}) == end) return false;
    }
    return !actual.gap;
  }
};

template <>
struct ArmFamily<family::ReadoutBackward> {
  using Arm = SeedArm;
  using Reach = SeedReach;
  using Facts = prefill_backward::Facts;
  using Read = prefill_backward::Reader;

  static constexpr std::array<const char*, 1> fields = {"lanes"};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/prefill_backward_arms.h";

  static constexpr Arm key(const Arm& a) { return a; }

  static constexpr Reach reach(const Facts& d) { return seed_reach(d); }

  static constexpr Arm arm(const Facts& d) { return reach(d).one(); }

  static std::string read(const Facts& d) { return "d_v=" + spell_interval(Read::d_v(d)); }

  static bool launch_reflects(const Facts& d) {
    const auto channels = Read::d_v(d).lo;
    const auto lanes = arm(d)[0];
    return channels > 2 * lanes && channels <= 4 * lanes;
  }
};

}  // namespace fsla::plan
