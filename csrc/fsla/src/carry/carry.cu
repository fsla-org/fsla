// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The compiled carry arms and the descriptor that selects one (docs/specs/kernels/carry/blackwell.md).
#include "carry/api.cuh"

#include <algorithm>
#include <limits>

#include "carry_plan/api.cuh"
#include "carry_plan/blackwell/launch.cuh"
#include "common/arch_runtime.cuh"
#include "common/select.cuh"
#include "common/state_page.cuh"
#include "plan/environment.h"
#include "plan/prefill/contract.h"

#include "carry/blackwell/launch.cuh"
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
      if (waves <= alone) chosen = bits;
    }
  });
  return chosen;
}

void dispatch(const plan::CarryCall& call, const blackwell::Arguments& args, int cluster_bits,
              bool dependent, cudaStream_t stream) {
  const auto arm = call.arm;
  auto operands = args;
  operands.batch.reciprocal = ~0u / args.batch.heads;
  operands.grid = blackwell::Grid::from(call);
  double divisor = 1.0;
  for (int i = 0; i < arm.levels; ++i) divisor *= 255.0;
  operands.unit = static_cast<float>(1.0 / divisor);
  const auto blocks = args.heads * call.blocks_per_writer();
  STD_TORCH_CHECK(blocks > 0 && blocks <= std::numeric_limits<int>::max(),
                  "carry grid exceeds the device X dimension");
  arm_switch<CarryArmSet>({arm.levels, arm.share, arm.window, arm.stamp}, [&](auto key) {
    using Row = decltype(key);
    const auto status =
        blackwell::launch<Row::values[0], Row::values[1], Row::values[2], Row::values[3]>(
            operands, blocks, 1 << cluster_bits, dependent, stream);
    FSLA_CUDA_CHECK(status);
  });
}

namespace {

using I64 = std::int64_t;
//: FIXED by the tile-major routing contract.
constexpr int kRowTokens = 64, kDigits = 16;

void operand(const Tensor& tensor, int device, Dtype dtype, Shape expected, const char* name) {
  check_operand(tensor, dtype, device, name);
  const auto dims = tensor.sizes();
  STD_TORCH_CHECK(
      dims.size() == expected.size() && std::equal(dims.begin(), dims.end(), expected.begin()),
      name, " needs ", shape(expected), ", got ", shape(dims));
  STD_TORCH_CHECK(reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr()) % alignof(uint4) == 0,
                  name, " requires a 16-byte aligned base");
}

void disjoint(const Tensor& out, const Tensor& in, int bytes) {
  const auto a = reinterpret_cast<std::uintptr_t>(out.const_data_ptr());
  const auto b = reinterpret_cast<std::uintptr_t>(in.const_data_ptr());
  STD_TORCH_CHECK(a + out.numel() <= b || b + in.numel() * bytes <= a,
                  "carry writable storage overlaps another operand");
}

void bind_routes(blackwell::Routes& routes, const carry_plan::blackwell::Mask* masks, int levels) {
  for (int i = 0; i < levels; ++i) {
    routes.masks[i] = masks[i].words;
    routes.ranges[i] = masks[i].output;
  }
}

}  // namespace

void run(Tensor num, Tensor den, Tensor workspace, Tensor density, std::vector<Tensor> masks,
         std::vector<I64> slots, std::vector<Tensor> read, std::vector<Tensor> write,
         Tensor write_factor, Tensor read_factor, Tensor values, std::optional<Tensor> state_in,
         std::optional<Tensor> state_out, std::vector<I64> descriptor, bool planned) {
  check_arch_table();
  STD_TORCH_CHECK(values.is_cuda(), "carry values must be CUDA");
  const auto device = values.get_device_index();
  const DeviceGuard guard(device);
  const auto& card = card_of(device);
  const auto facts = plan::checked_descriptor<plan::prefill::Kernel>(descriptor, device, "carry");
  const auto call = plan::carry_call(facts);
  const int levels = call.arm.levels;
  STD_TORCH_CHECK(levels && read.size() == levels && write.size() == levels,
                  "carry needs read and write digits for each level");
  STD_TORCH_CHECK(call.tokens > 0 && call.tokens % kRowTokens == 0,
                  "carry takes whole 64-token row tiles");
  STD_TORCH_CHECK(call.stateful == (state_in || state_out),
                  "carry state presence disagrees with the descriptor");
  const auto dims = values.sizes();
  STD_TORCH_CHECK(dims.size() == 4 && dims[0] > 0 && dims[2] > 0 && call.batch_terms % dims[0] == 0,
                  "carry values need [batch, tokens, write heads, d_v]");
  const auto batch = dims[0], heads = dims[2], term_planes = call.batch_terms / batch;
  const I64 writers = batch * heads;
  STD_TORCH_CHECK(term_planes % heads == 0 && term_planes / heads >= 1
                      && term_planes / heads <= plan::kMaxReadTerms,
                  "carry needs 1 to ", plan::kMaxReadTerms, " read terms per head");
  operand(values, device, Dtype::BFloat16, {batch, call.tokens, heads, call.channels},
          "carry values");
  const auto rows = writers * call.tokens;
  STD_TORCH_CHECK(rows <= std::numeric_limits<int>::max(),
                  "carry value row exceeds the index range");
  const I64 pages = (I64{1} << call.total_bits) / state_page::kLeaves;
  const state_page::Geometry layout{(static_cast<unsigned>(call.channels) + 31) & ~31u};
  if (state_in)
    operand(*state_in, device, Dtype::Byte, {writers, pages, layout.atom()}, "carry state_in");
  if (state_out)
    operand(*state_out, device, Dtype::Byte, {writers, pages, layout.atom()}, "carry state_out");
  if (state_in && state_out && state_in->const_data_ptr() != state_out->const_data_ptr())
    disjoint(*state_out, *state_in, 1);

  blackwell::Arguments args{};
  args.heads = static_cast<int>(writers);
  args.batch.heads = static_cast<unsigned>(heads);
  args.tokens = call.tokens;
  args.channels = call.channels;
  args.read_terms = static_cast<int>(term_planes / heads);
  args.values = static_cast<const __nv_bfloat16*>(values.const_data_ptr());
  if (state_in) args.state_in = state_in->const_data_ptr<std::uint8_t>();
  if (state_out) args.state_out = state_out->mutable_data_ptr<std::uint8_t>();
  const auto check = [&](const Tensor& input, int bytes) {
    disjoint(workspace, input, bytes);
    if (state_out) disjoint(*state_out, input, bytes);
  };
  operand(write_factor, device, Dtype::Float, {batch, heads, call.tokens}, "carry writer factor");
  operand(read_factor, device, Dtype::Float, {batch, term_planes, call.tokens},
          "carry term factor");
  check(write_factor, 4);
  check(read_factor, 4);
  args.write_factor = write_factor.const_data_ptr<float>();
  args.read_factor = read_factor.const_data_ptr<float>();
  check(values, 2);
  if (state_in) disjoint(workspace, *state_in, 1);
  if (state_out) {
    disjoint(workspace, *state_out, 1);
    disjoint(*state_out, density, 1);
    for (const auto& mask : masks) disjoint(*state_out, mask, 4);
  }
  const int tiles = call.tokens / kRowTokens;
  for (int i = 0; i < levels; ++i) {
    const int blocks = call.widths[i] / kDigits;
    args.tile_bytes[i] = call.widths[i] * kRowTokens;
    operand(read[i], device, Dtype::Byte, {batch, term_planes, tiles, blocks, kRowTokens, kDigits},
            "carry read");
    operand(write[i], device, Dtype::Byte, {batch, heads, tiles, blocks, kRowTokens, kDigits},
            "carry write");
    check(read[i], 1);
    check(write[i], 1);
    args.read[0].digits[i] = read[i].const_data_ptr<std::uint8_t>();
    args.write.digits[i] = write[i].const_data_ptr<std::uint8_t>();
  }

  const std::vector<I64> widths(call.widths, call.widths + levels);
  const int cluster = cluster_bits(call, writers, card.sms);
  const auto plan_args =
      carry_plan::prepare(call, device, writers, workspace, density, masks, slots, widths, cluster);
  args.record = plan_args.record;
  for (int g = 0; g < args.read_terms; ++g) bind_routes(args.read[g], plan_args.masks[g], levels);
  bind_routes(args.write, plan_args.masks[args.read_terms], levels);
  operand(num, device, Dtype::Float, {batch, heads, call.tokens, call.channels}, "carry num");
  operand(den, device, Dtype::Float, {batch, heads, call.tokens}, "carry den");
  check(num, 4);
  check(den, 4);
  args.num = num.mutable_data_ptr<float>();
  args.den = den.mutable_data_ptr<float>();
  const auto stream = current_stream(device);
  if (!planned) carry_plan::dispatch(call, plan_args, card.sms, stream);
  //: An isolated fold has a ready plan. Its stream predecessor may be the stopwatch.
  dispatch(call, args, cluster, !planned, stream);
}

}  // namespace fsla::carry
