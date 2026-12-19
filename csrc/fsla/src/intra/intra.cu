// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The compiled intra arms and the descriptor that selects one (docs/specs/kernels/intra/blackwell.md).
#include "intra/api.cuh"

#include "common/arm_switch.cuh"
#include "intra/blackwell/launch.cuh"
#include "intra_selection.inc"
#include "plan/prefill_arms.h"

namespace fsla::intra {

FSLA_DEFINE_ARM_SET(IntraArmSet, INTRA);

std::vector<std::vector<std::int64_t>> arms() { return IntraArmSet::rows(); }

void dispatch(const plan::IntraArm& arm, const blackwell::Arguments& args, std::int64_t blocks,
              cudaStream_t stream) {
  arm_switch<IntraArmSet>({arm.channels, arm.window, arm.stamp}, [&](auto key) {
    using Row = decltype(key);
    blackwell::launch<Row::values[0], Row::values[1], Row::values[2]>(args, blocks, stream);
  });
}

}  // namespace fsla::intra
