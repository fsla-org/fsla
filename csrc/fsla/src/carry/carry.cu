// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The compiled carry arms and the descriptor that selects one (docs/specs/kernels/carry/blackwell.md).
#include "carry/api.cuh"

#include "common/torch_seam.cuh"
#include "carry_selection.inc"
#include "common/arm_switch.cuh"
#include "plan/prefill_arms.h"

namespace fsla::carry {

FSLA_DEFINE_ARM_SET(CarryArmSet, CARRY);

std::vector<std::vector<std::int64_t>> arms() { return CarryArmSet::rows(); }

//: The largest cluster the card's occupancy takes in the unclustered launch's waves.
int cluster_bits(const plan::CarryCall& call, std::int64_t heads, int sms) {
  const auto arm = call.arm;
  const std::int64_t blocks = heads * call.blocks_per_writer();
  const std::int64_t alone = (blocks + sms - 1) / sms;
  int chosen = 0;
  //: The unstamped arm answers for every arm of its shape, so the planner's own entry and a
  //: stamped carry get one cluster.
  arm_switch<CarryArmSet>({arm.levels, arm.share, arm.window, 0}, [&](auto key) {
    using Row = decltype(key);
    for (int bits = call.cluster_bits(); bits > 0 && !chosen; --bits) {
      const std::int64_t resident =
          blackwell::resident_clusters<Row::values[0], Row::values[1], Row::values[2],
                                       Row::values[3]>(1 << bits);
      if (resident <= 0) continue;
      const std::int64_t waves = ((blocks >> bits) + resident - 1) / resident;
      if (waves <= alone || bits == 1) chosen = bits;
    }
  });
  STD_TORCH_CHECK(chosen, "carry needs at least one resident CTA pair");
  return chosen;
}

}  // namespace fsla::carry
