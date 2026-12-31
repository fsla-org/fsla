// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The plan and signed scan are ordered on the caller's stream.
#include "carry_backward_write/api.cuh"

#include "common/carry/scan_host.cuh"
#include "carry_backward_write/blackwell/launch.cuh"
#include "carry_backward_write_selection.inc"

namespace fsla::carry_backward_write {

FSLA_DEFINE_ARM_SET(CarryBackwardWriteArmSet, CARRY_BACKWARD_WRITE);

std::vector<std::vector<std::int64_t>> arms() { return CarryBackwardWriteArmSet::rows(); }

using I64 = std::int64_t;

std::vector<I64> bytes(I64 device, std::vector<I64> masked, std::vector<I64> widths,
                       std::vector<I64> descriptor, std::optional<I64> allowance) {
  STD_TORCH_CHECK(!allowance || *allowance >= 0, "negative workspace allowance");
  STD_TORCH_CHECK(device >= 0 && device <= std::numeric_limits<int>::max(), "invalid device index");
  const auto binding = carry_backward_plan::binding_of(static_cast<int>(device), widths, "write",
                                                       descriptor, "carry_backward_write");
  binding.size(masked);
  //: No numerical allocation beyond the separately charged planning workspace.
  return {0, 1};
}

void run(std::vector<Tensor> read, std::vector<Tensor> write, std::vector<Tensor> read_scale,
         std::vector<Tensor> write_scale, std::vector<Tensor> masks, std::vector<I64> slots,
         std::vector<I64> widths, Tensor density, Tensor values, Tensor dn, Tensor dd,
         std::vector<Tensor> gradients, Tensor dv, std::optional<Tensor> state, Tensor workspace,
         Tensor scratch, std::vector<I64> descriptor) {
  const auto device = check_arch_table(values, "carry_backward_write values");
  const DeviceGuard guard(device);
  const auto binding =
      carry_backward_plan::binding_of(device, widths, "write", descriptor, "carry_backward_write");
  const auto& call = binding.call;
  const auto& arm = call.arm;
  blackwell::Inputs args{};
  auto plan_args = carry::pullback::bind_scan<true>(
      args, binding, device, read, write, read_scale, write_scale, masks, slots, widths, density,
      values, dn, dd, gradients, &dv, state, workspace, scratch);
  const auto stream = current_stream(device);
  const auto sms = card_of(device).sms;
  const auto boxes = static_cast<unsigned>(binding.writers * call.boxes_per_writer());
  arm_switch<CarryBackwardWriteArmSet>({arm.levels, arm.share, arm.window}, [&](auto key) {
    using Row = decltype(key);
    args.cluster = carry::pullback::physical_cluster(
        boxes, call.slices(), sms, plan_args.source.cluster,
        blackwell::capacity<Row::values[0], Row::values[1], Row::values[2]>);
    plan_args.capacity = args.cluster;
    carry_backward_plan::dispatch(call, plan_args, sms, stream);
    FSLA_CUDA_CHECK((blackwell::launch<Row::values[0], Row::values[1], Row::values[2]>(
        args, boxes, call.slices(), stream)));
  });
}

}  // namespace fsla::carry_backward_write
