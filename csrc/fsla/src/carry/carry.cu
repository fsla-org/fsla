// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The compiled carry arms and the descriptor that selects one (docs/specs/kernels/carry/blackwell.md).
#include "carry/api.cuh"

#include "carry/blackwell/launch.cuh"
#include "carry_selection.inc"
#include "common/arm_switch.cuh"
#include "common/tensor_map.cuh"
#include "plan/prefill_arms.h"

namespace fsla::carry {

FSLA_DEFINE_ARM_SET(CarryArmSet, CARRY);

std::vector<std::vector<std::int64_t>> arms() { return CarryArmSet::rows(); }

void dispatch(const plan::CarryCall& call, const blackwell::Arguments& args, cudaStream_t stream) {
  const auto arm = call.arm;
  auto operands = args;
  operands.batch.reciprocal = ~0u / args.batch.heads;
  operands.grid = blackwell::Grid::from(call);
  const auto blocks = args.heads * call.blocks_per_writer();
  arm_switch<CarryArmSet>({arm.levels, arm.share, arm.window, arm.stamp}, [&](auto key) {
    using Row = decltype(key);
    operands.value_map = gather_map<Row::values[1]>(
        args.values, args.channels, static_cast<std::int64_t>(args.heads) * args.tokens);
    blackwell::launch<Row::values[0], Row::values[1], Row::values[2], Row::values[3]>(
        operands, blocks, stream);
  });
}

}  // namespace fsla::carry
