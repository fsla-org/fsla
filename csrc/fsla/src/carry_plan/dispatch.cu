// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One selection across the compiled planning arms (docs/specs/kernels/carry_plan/blackwell.md).
#include "carry_plan/api.cuh"
#include "carry/api.cuh"

#include <algorithm>
#include <array>

#include "carry_plan/blackwell/launch.cuh"
#include "common/arch_runtime.cuh"
#include "plan/environment.h"
#include "plan/prefill/contract.h"
#include "carry_plan_selection.inc"
#include "common/arm_switch.cuh"
#include "common/select.cuh"
#include "plan/prefill_arms.h"

namespace fsla::carry_plan {

FSLA_DEFINE_ARM_SET(CarryPlanArmSet, CARRY_PLAN);

std::vector<std::vector<std::int64_t>> arms() { return CarryPlanArmSet::rows(); }

namespace {

using I64 = std::int64_t;

void check_masks(const std::vector<Tensor>& masks, const std::vector<I64>& slots,
                 const plan::CarryCall& call, const Tensor& density, int device,
                 blackwell::Arguments& args, std::array<int, 2>& masked) {
  constexpr int kLevels = plan::kCarryMaxLevels;
  const I64 groups = (I64{call.tokens} + 31) / 32;
  STD_TORCH_CHECK(slots.size() == masks.size() && slots.size() <= std::size(args.slots),
                  "carry_plan needs one slot for each present mask");
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const auto slot = slots[i];
    STD_TORCH_CHECK(slot >= 0 && slot < (args.read_terms + 1) * kLevels,
                    "carry_plan mask slot outside the mask rows: ", slot);
    const int row = static_cast<int>(slot / kLevels);
    const int level = static_cast<int>(slot % kLevels);
    auto& plane = args.masks[row][level];
    STD_TORCH_CHECK(level < call.arm.levels && !plane.words,
                    "carry_plan invalid or repeated mask slot ", slot);
    const auto& mask = masks[i];
    check_operand(mask, Dtype::Int, device, "carry_plan mask");
    const auto dims = mask.sizes();
    STD_TORCH_CHECK(dims.size() == 4 && dims[0] == density.sizes()[0]
                        && dims[1] == density.sizes()[1] && dims[2] == groups
                        && dims[3] == call.widths[level],
                    "carry_plan mask ", slot,
                    " needs [batch, write heads, token words, aligned width], got ", shape(dims));
    plane.words = reinterpret_cast<const std::uint32_t*>(mask.const_data_ptr<std::int32_t>());
    STD_TORCH_CHECK(reinterpret_cast<std::uintptr_t>(plane.words) % alignof(uint4) == 0,
                    "carry_plan mask ", slot, " requires a 16-byte aligned base");
    plane.writer_words = groups * call.widths[level];
    args.largest_writer_words = std::max(args.largest_writer_words, groups * call.widths[level]);
    args.slots[args.planes++] = static_cast<int>(slot);
    masked[row == args.read_terms] |= 1 << level;
  }
}

void disjoint(const Tensor& storage, const Tensor& operand) {
  const auto start = reinterpret_cast<std::uintptr_t>(storage.const_data_ptr());
  const auto input = reinterpret_cast<std::uintptr_t>(operand.const_data_ptr());
  const auto item =
      operand.scalar_type() == Dtype::Int ? sizeof(std::int32_t) : sizeof(std::uint8_t);
  STD_TORCH_CHECK(start + storage.numel() <= input || input + operand.numel() * item <= start,
                  "carry_plan workspace overlaps an input");
}

}  // namespace

void run(Tensor workspace, Tensor density, std::vector<Tensor> masks, std::vector<I64> slots,
         std::vector<I64> widths, I64 batch_terms, I64 writers, I64 tokens, I64 channels,
         std::vector<I64> descriptor) {
  check_arch_table();
  STD_TORCH_CHECK(density.is_cuda(), "carry_plan density must be CUDA");
  const auto device = density.get_device_index();
  const DeviceGuard guard(device);
  const auto& card = card_of(device);
  const auto facts =
      plan::checked_descriptor<plan::prefill::Kernel>(descriptor, device, "carry_plan");
  const auto call = plan::carry_call(facts);
  const auto& arm = call.arm;
  STD_TORCH_CHECK(arm.levels && static_cast<int>(widths.size()) == arm.levels,
                  "carry_plan needs the descriptor's levels and a stored_level permutation");
  STD_TORCH_CHECK(
      tokens == call.tokens && channels == call.channels && batch_terms == call.batch_terms,
      "carry_plan tokens, d_v and batch terms must match the descriptor");
  const auto args = prepare(call, device, writers, workspace, density, masks, slots, widths);
  dispatch(call, args, card.sms, current_stream(device));
}

blackwell::Arguments prepare(const plan::CarryCall& call, int device, I64 writers,
                             Tensor& workspace, const Tensor& density,
                             const std::vector<Tensor>& masks, const std::vector<I64>& slots,
                             const std::vector<I64>& widths) {
  const auto arm = call.arm;
  const I64 tokens = call.tokens;
  const I64 batch_terms = call.batch_terms;
  blackwell::Arguments args{};
  args.channels = call.channels;
  STD_TORCH_CHECK(writers > 0 && batch_terms % writers == 0 && batch_terms / writers >= 1
                      && batch_terms / writers <= plan::kMaxReadTerms,
                  "carry_plan needs 1 to ", plan::kMaxReadTerms, " read terms per head");
  STD_TORCH_CHECK(call.grid_fits(writers), "carry grid exceeds the launch range");
  args.writers = static_cast<unsigned>(writers);
  args.token_words = (tokens + 31) / 32;
  args.read_terms = static_cast<int>(batch_terms / writers);
  for (int i = 0; i < arm.levels; ++i) {
    STD_TORCH_CHECK(widths[i] == call.widths[i], "carry_plan aligned width at level ", i,
                    " must match the descriptor, expected ", call.widths[i]);
    args.widths[i] = call.widths[i];
    args.order[i] = call.order[i];
  }
  check_operand(density, Dtype::Byte, device, "carry_plan density");
  const auto dims = density.sizes();
  STD_TORCH_CHECK(dims.size() == 4 && dims[0] > 0 && dims[1] > 0 && dims[0] * dims[1] == writers
                      && dims[2] == args.read_terms + 1 && dims[3] == arm.levels,
                  "carry_plan density needs [batch, write heads, 1 + read_terms, levels], got ",
                  shape(dims));
  args.density = density.const_data_ptr<std::uint8_t>();
  std::array<int, 2> masked{};
  check_masks(masks, slots, call, density, device, args, masked);
  const auto bound =
      plan::carry_shape(widths, masked, batch_terms, writers).workspace(writers, tokens);
  check_operand(workspace, Dtype::Byte, device, "carry_plan workspace");
  STD_TORCH_CHECK(bound && workspace.sizes().size() == 1 && workspace.numel() >= bound,
                  "carry_plan workspace needs ", bound, " bytes");
  disjoint(workspace, density);
  auto* storage = workspace.mutable_data_ptr<std::uint8_t>();
  STD_TORCH_CHECK(reinterpret_cast<std::uintptr_t>(storage) % alignof(plan::CarryPlan) == 0,
                  "carry_plan workspace must be aligned to the plan record");
  args.records = reinterpret_cast<plan::CarryPlan*>(storage);
  auto* output = reinterpret_cast<std::uint32_t*>(args.records + writers);
  for (int i = 0; i < args.planes; ++i) {
    disjoint(workspace, masks[i]);
    const int slot = args.slots[i];
    const int level = slot % plan::kCarryMaxLevels;
    auto& plane = args.masks[slot / plan::kCarryMaxLevels][level];
    plane.output = output;
    output += masks[i].numel();
  }
  args.cluster = args.planes ? carry::cluster_width(call, writers, card_of(device).sms) : 1;
  return args;
}

dim3 blackwell::cooperative_grid(const Arguments& args, int sms, int resident, int words) {
  STD_TORCH_CHECK(resident > 0, "carry_plan cannot fit a cooperative block");
  const int planes = std::max(1, args.planes);
  const int available = sms * resident / planes;
  STD_TORCH_CHECK(available, "carry_plan cannot publish all mask planes in a cooperative grid");
  const auto groups = std::min<unsigned>(args.writers, available);
  const auto work = args.planes ? (args.largest_writer_words - 1) / words + 1 : 1;
  const auto blocks = std::min<std::int64_t>(work, available / groups);
  return dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(planes), groups);
}

void dispatch(const plan::CarryCall& call, const blackwell::Arguments& args, int sms,
              cudaStream_t stream) {
  const auto arm = call.arm;
  arm_switch<CarryPlanArmSet>({arm.levels, arm.share, arm.window, arm.stamp}, [&](auto key) {
    using Row = decltype(key);
    const auto status =
        blackwell::launch<Row::values[0], Row::values[1], Row::values[2], Row::values[3]>(args, sms,
                                                                                          stream);
    FSLA_CUDA_CHECK(status);
  });
}

}  // namespace fsla::carry_plan
