// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One selection across the compiled planning arms (docs/specs/kernels/carry_plan/blackwell.md).
#include "carry_plan/api.cuh"

#include "carry_plan/blackwell/launch.cuh"
#include "carry_plan_selection.inc"
#include "common/arm_switch.cuh"
#include "common/select.cuh"
#include "plan/prefill_arms.h"

namespace fsla::carry_plan {

FSLA_DEFINE_ARM_SET(CarryPlanArmSet, CARRY_PLAN);

std::vector<std::vector<std::int64_t>> arms() { return CarryPlanArmSet::rows(); }

void dispatch(const plan::prefill::Facts& descriptor, const blackwell::Arguments& args,
              const Card& card, cudaStream_t stream) {
  const auto arm = plan::carry_arm(descriptor);
  arm_switch<CarryPlanArmSet>({arm.levels, arm.share, arm.window, arm.stamp}, [&](auto key) {
    using Row = decltype(key);
    blackwell::launch<Row::values[0], Row::values[1], Row::values[2], Row::values[3]>(
        args, card.sms, stream);
  });
}

}  // namespace fsla::carry_plan
