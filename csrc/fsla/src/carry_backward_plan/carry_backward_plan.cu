// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The byte query and launch validate the same physical scan and logical tail.
#include "carry_backward_plan/api.cuh"
#include "carry_backward_plan/host.cuh"

#include <algorithm>
#include <limits>

#include "carry_backward_plan/blackwell/launch.cuh"
#include "carry/api.cuh"
#include "carry_plan/api.cuh"
#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/select.cuh"
#include "plan/carry_backward_arms.h"
#include "plan/environment.h"
#include "plan/prefill/contract.h"
#include "plan/prefill_backward/contract.h"
#include "plan/produce_layout.h"
#include "carry_backward_plan_selection.inc"

namespace fsla::carry_backward_plan {

FSLA_DEFINE_ARM_SET(CarryBackwardPlanArmSet, CARRY_BACKWARD_PLAN);

std::vector<std::vector<std::int64_t>> arms() { return CarryBackwardPlanArmSet::rows(); }

using I64 = std::int64_t;

I64 Binding::size(const std::vector<I64>& masked) const {
  const auto& c = call;
  STD_TORCH_CHECK(masked.size() == 2, "expected masked read and write level bits");
  I64 bits = 0;
  for (int side = 0; side < 2; ++side) {
    STD_TORCH_CHECK(masked[side] >= 0 && masked[side] < (1 << c.arm.levels),
                    "backward plan mask bits exceed the level count");
    const auto rows = side ? writers : c.batch_terms;
    for (int j = 0; j < c.arm.levels; ++j) {
      if ((masked[side] >> j) & 1) bits += rows * c.widths[j] * (1 + int(side == int(reverse)));
    }
  }
  //: token_rows_fit bounds the full product including duplicated support.
  return writers * sizeof(plan::BackwardPlan) + bits * (c.tokens / 32) * sizeof(std::uint32_t);
}

Binding binding_of(int device, const std::vector<I64>& widths, const std::string& consumer,
                   const std::vector<I64>& descriptor, std::string_view serving) {
  STD_TORCH_CHECK(consumer == "read" || consumer == "write", "invalid carry scan consumer");
  const auto facts =
      plan::checked_descriptor<plan::prefill_backward::Kernel>(descriptor, device, serving);
  const auto [call, logical, terms, heads] = plan::backward_carry_call(facts);
  if constexpr (plan::prefill::Kernel::narrowed) {
    const auto arms = carry::arms();
    const std::vector<I64> required{call.arm.levels, call.arm.share, call.arm.window, 0};
    STD_TORCH_CHECK(std::find(arms.begin(), arms.end(), required) != arms.end(),
                    "backward replay needs the forward arm omitted by ",
                    plan::prefill::Kernel::contract_name);
  }
  STD_TORCH_CHECK(call.arm.levels && int(widths.size()) == call.arm.levels,
                  "backward plan needs matching levels and a storage permutation");
  STD_TORCH_CHECK(
      call.channels % 8 == 0 && plan::ProduceLayout::tiled_tokens(logical) == call.tokens,
      "backward plan needs complete value pieces and exactly the padded token extent");
  STD_TORCH_CHECK(call.batch_terms % (heads * terms) == 0
                      && plan::token_rows_fit(call.batch_terms, call.tokens)
                      && call.grid_fits(call.batch_terms / terms),
                  "invalid backward writer count, scan grid or row extent");
  for (int j = 0; j < call.arm.levels; ++j) {
    STD_TORCH_CHECK(
        widths[j] > 0 && widths[j] <= call.widths[j]
            && (call.widths[j] == plan::CarryLayout::kUnit || widths[j] > call.widths[j] / 2),
        "logical width disagrees with backward descriptor at level ", j);
  }
  return {call, call.batch_terms / terms, heads, static_cast<unsigned>(logical),
          consumer == "write"};
}

std::vector<I64> bytes(I64 device, std::vector<I64> masked, std::vector<I64> widths,
                       std::string consumer, std::vector<I64> descriptor,
                       std::optional<I64> allowance) {
  STD_TORCH_CHECK(device >= 0 && device <= std::numeric_limits<int>::max(), "invalid device index");
  const auto binding = binding_of(static_cast<int>(device), widths, consumer, descriptor);
  const auto payload = binding.size(masked);
  constexpr I64 alignment = alignof(plan::BackwardPlan);
  STD_TORCH_CHECK(!allowance || *allowance >= payload + alignment - 1,
                  "carry backward plan allowance below minimum");
  return {payload, alignment};
}

void run(Tensor workspace, Tensor density, std::vector<Tensor> masks, std::vector<I64> slots,
         std::vector<I64> widths, std::string consumer, std::vector<I64> descriptor) {
  const auto device = check_arch_table(density, "carry_backward_plan density");
  const DeviceGuard guard(device);
  const auto binding = binding_of(device, widths, consumer, descriptor);
  const auto args = prepare(binding, device, workspace, density, masks, slots);
  dispatch(binding.call, args, card_of(device).sms, current_stream(device));
}

blackwell::Arguments prepare(const Binding& binding, int device, Tensor& workspace,
                             const Tensor& density, const std::vector<Tensor>& masks,
                             const std::vector<std::int64_t>& slots) {
  const auto& call = binding.call;
  const auto terms = call.batch_terms / binding.writers;
  STD_TORCH_CHECK(density.sizes().size() == 4 && density.sizes()[1] == binding.heads,
                  "backward plan density must match the descriptor's write heads");
  const std::vector<I64> aligned(call.widths, call.widths + call.arm.levels);
  STD_TORCH_CHECK(std::is_sorted(slots.begin(), slots.end()),
                  "backward plan needs masks in slot order");

  blackwell::Arguments args{};
  args.source =
      carry_plan::prepare(call, device, binding.writers, workspace, density, masks, slots, aligned);
  auto& source = args.source;
  STD_TORCH_CHECK(source.read_terms == terms, "backward plan read terms mismatch");
  std::vector<I64> masked(2);
  for (const auto slot : slots)
    masked[slot / plan::kCarryMaxLevels == terms] |= 1 << (slot % plan::kCarryMaxLevels);
  STD_TORCH_CHECK(workspace.numel() == binding.size(masked),
                  "backward plan workspace size mismatch");
  args.records = reinterpret_cast<plan::BackwardPlan*>(source.records);
  args.logical = binding.logical;
  args.mean_rows = float(binding.logical) / (1 + (binding.logical - 1) / call.arm.window);
  args.reverse = binding.reverse;

  auto* next = reinterpret_cast<std::uint32_t*>(args.records + source.writers);
  for (int j = 0; j < source.planes; ++j) {
    const int slot = source.slots[j];
    auto& mask = source.masks[slot / plan::kCarryMaxLevels][slot % plan::kCarryMaxLevels];
    mask.output = next;
    next += masks[j].numel();
  }
  for (int j = 0; j < source.planes; ++j) {
    const int slot = source.slots[j];
    if ((slot / plan::kCarryMaxLevels == terms) == args.reverse) {
      args.support[slot] = next;
      next += masks[j].numel();
    }
  }

  args.capacity = source.cluster;
  return args;
}

void dispatch(const plan::CarryCall& call, const blackwell::Arguments& args, int sms,
              cudaStream_t stream) {
  const auto& arm = call.arm;
  arm_switch<CarryBackwardPlanArmSet>({arm.levels, arm.share, arm.window}, [&](auto key) {
    using Row = decltype(key);
    FSLA_CUDA_CHECK(
        (blackwell::launch<Row::values[0], Row::values[1], Row::values[2]>(args, sms, stream)));
  });
}

}  // namespace fsla::carry_backward_plan
