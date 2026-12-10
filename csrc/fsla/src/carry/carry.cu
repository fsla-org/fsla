// THE CARRY -- hand CUDA: one CTA a multiprocessor, a box of one batch-head's leaves for the call. Design of record: docs/specs/kernels/carry.md.
// Gate: `csrc/fsla/src/carry/tests/test_carry_supply.py` (each ring's slots, as its first consumer takes them, against the masks' ANDs and the bundle's planes, exactly).
//
// The op's host half: its operands checked, the planning launch, then the carry's arm launched dependent on it. The device half is carry_kernel.cuh. Built so
// far: the skeleton and the supply; the folds and the readout are stubs, so the outputs and the state's planes are checked and left as they are.

#include "common/torch_seam.cuh"

#include "carry.cuh"
#include "carry_kernel.cuh"
#include "carry_launch.cuh"
#include "carry_plan/carry_plan.cuh"
#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/select.cuh"
#include "carry_selection.inc"
#include "plan/carry_plan.h"
#include "plan/environment.h"
#include "plan/levels.h"
#include "plan/prefill/contract.h"
#include "plan/prefill_arms.h"
#include "plan/prefill_launch.h"

namespace fsla {
namespace carry {

//: THE CARRY'S ARM SET over the generated selection header: the key `(levels, share, window, state, stamp)` -- see docs/rules/kernels/uniform-switch.md
FSLA_DEFINE_ARM_SET(CarryArmSet, CARRY);

std::vector<std::vector<int64_t>> fsla_carry_arms() { return CarryArmSet::rows(); }

namespace {

//: THE CALL: its operands checked, the planning launch made (`planned` false) or its workspace taken as a planning launch of this
//: call left it (`planned`: the carry's kernel alone), then the carry's arm launched
void call(const std::vector<Tensor>& masks, const std::vector<int64_t>& slots,
          const std::vector<Tensor>& read_rows, const std::vector<Tensor>& write_rows,
          const std::vector<Tensor>& write_scales, const std::vector<int64_t>& widths,
          const Tensor& values, const Tensor& density, int64_t inner,
          const std::vector<int64_t>& order, const std::optional<Tensor>& state_in,
          const std::optional<Tensor>& state_out, Tensor& workspace, Tensor& num, Tensor& den,
          const std::vector<int64_t>& descriptor, const std::optional<Tensor>& dump, bool planned) {
  STD_TORCH_CHECK(values.is_cuda(), "carry's values are on a card");
  const int device = values.get_device_index();
  const plan::PrefillDescriptor d =
      plan::checked_descriptor<plan::prefill::Kernel>(descriptor, device);
  const plan::PrefillLaunch launch = plan::prefill_launch(d);
  const plan::CarryArm arm = plan::carry_arm(d);
  const int levels = launch.levels;

  check_operand(values, Dtype::BFloat16, device, "carry's values");
  check_operand(num, Dtype::Float, device, "carry's num");
  check_operand(den, Dtype::Float, device, "carry's den");
  STD_TORCH_CHECK(values.dim() == 4 && num.dim() == 4 && den.dim() == 3,
                  "carry takes values [B, T, H_w, d_v], num [B, T, H, d_v] and den [B, T, H]");
  const std::int64_t batch = values.size(0), tokens = values.size(1), write_heads = values.size(2);
  const std::int64_t dv = values.size(3), heads = num.size(2);
  STD_TORCH_CHECK(num.size(0) == batch && num.size(1) == tokens && num.size(3) == dv
                      && den.size(0) == batch && den.size(1) == tokens && den.size(2) == heads,
                  "carry's num and den are the call's [B, T, H, d_v] and [B, T, H]");
  STD_TORCH_CHECK(write_heads >= 1 && heads % write_heads == 0
                      && heads / write_heads <= plan::kPlanMaxReadHeads,
                  "carry takes 1 to 8 read heads a write head");
  STD_TORCH_CHECK(dv == launch.stored || plan::prefill_stored_width(dv) == launch.stored,
                  "carry's values are the descriptor's width");
  STD_TORCH_CHECK(dv % 8 == 0, "carry's value width is whole 16-byte pieces: a multiple of 8, got ",
                  dv);
  STD_TORCH_CHECK(reinterpret_cast<std::uintptr_t>(values.data_ptr()) % 16 == 0,
                  "carry's values are 16-byte aligned");
  STD_TORCH_CHECK(tokens >= 1 && tokens % detail::kRowTokens == 0,
                  "carry takes whole 64-token row tiles, got ", tokens, " tokens");
  STD_TORCH_CHECK(
      static_cast<int>(widths.size()) == levels && static_cast<int>(order.size()) == levels
          && static_cast<int>(read_rows.size()) == levels
          && static_cast<int>(write_rows.size()) == levels
          && static_cast<int>(write_scales.size()) == levels,
      "carry takes the descriptor's ", levels, " levels of rows, scales, widths and order");
  detail::Args a{};
  //: THE STATE'S PLANES, each the dense state's pages at the stored width: uint8 [B H_w, N / 16, page bytes]; a stateful arm's folds load the one
  //: handed in and store the one handed out, and a stateless arm takes neither
  std::int64_t leaves = 1;
  for (const std::int64_t width : widths) leaves *= width;
  const std::int64_t page_bytes =
      state_page::Geometry{static_cast<std::uint32_t>(launch.stored)}.atom();
  for (const std::optional<Tensor>* plane : {&state_in, &state_out}) {
    if (!plane->has_value()) continue;
    check_operand(**plane, Dtype::Byte, device, "carry's state plane");
    STD_TORCH_CHECK(launch.stateful,
                    "carry's call is stateless by its descriptor and takes no state plane");
    STD_TORCH_CHECK(
        (*plane)->numel() == batch * write_heads * (leaves / state_page::kLeaves) * page_bytes,
        "carry's state plane is uint8 [B H_w, N / 16, ", page_bytes, "]");
    STD_TORCH_CHECK(reinterpret_cast<std::uintptr_t>((*plane)->data_ptr()) % 16 == 0,
                    "carry's state plane is 16-byte aligned");
  }
  if (state_in.has_value()) a.state_in = static_cast<const std::uint8_t*>(state_in->data_ptr());
  if (state_out.has_value()) a.state_out = static_cast<std::uint8_t*>(state_out->data_ptr());
  a.stored = launch.stored;
  //: the digits' unit to the call's depth, rounded to fp32 once
  double unit = 1.0;
  for (int l = 0; l < levels; ++l) unit /= 255.0;
  a.unit = static_cast<float>(unit);
  const int group = static_cast<int>(heads / write_heads);
  for (int l = 0; l < levels; ++l) {
    const std::size_t at = static_cast<std::size_t>(l);
    const std::int64_t width = widths[at];
    STD_TORCH_CHECK(width == std::int64_t{1} << launch.width_bits[l] && width >= detail::kLineBytes,
                    "carry's level ", l, " is the descriptor's width, 16 digits or more");
    const std::int64_t tiles = tokens / detail::kRowTokens, blocks = width / detail::kLineBytes;
    const Tensor* rows[plan::kPlanSides] = {};
    rows[plan::kPlanRead] = &read_rows[at];
    rows[plan::kPlanWrite] = &write_rows[at];
    for (int side = 0; side < plan::kPlanSides; ++side) {
      const Tensor& r = *rows[side];
      check_operand(r, Dtype::Byte, device, "carry's rows");
      STD_TORCH_CHECK(r.numel()
                          == batch * (side == plan::kPlanRead ? heads : write_heads) * tiles
                                 * blocks * detail::kRowTokens * detail::kLineBytes,
                      "carry's rows are uint8 [B, heads, T / 64, width / 16, 64, 16]");
      STD_TORCH_CHECK(reinterpret_cast<std::uintptr_t>(r.data_ptr()) % 16 == 0,
                      "carry's rows are 16-byte aligned");
      //: a row's place is a 32-bit count of 1,024-byte row tiles
      STD_TORCH_CHECK(
          r.numel() / (detail::kRowTokens * detail::kLineBytes) < (std::int64_t{1} << 31),
          "carry's rows hold fewer than 2^31 row tiles");
      a.rows[side][l] = static_cast<const std::uint8_t*>(r.data_ptr());
    }
    const Tensor& s = write_scales[at];
    check_operand(s, Dtype::Float, device, "carry's write scales");
    STD_TORCH_CHECK(s.numel() == batch * write_heads * tokens,
                    "carry's write scales are fp32 [B, H_w, T]");
    a.scales[l] = static_cast<const float*>(s.data_ptr());
    a.width_bits[l] = launch.width_bits[l];
    STD_TORCH_CHECK(order[at] >= 0 && order[at] < levels, "carry's order names the call's levels");
    a.order[l] = static_cast<int>(order[at]);
  }
  STD_TORCH_CHECK(inner == order[static_cast<std::size_t>(levels - 1)],
                  "carry's storage-innermost level is its order's last");

  //: THE PLANNING LAUNCH: the search and the range words, the workspace's layout its own; not made over a planned workspace
  const std::vector<int64_t> each = {batch * heads, batch * write_heads};
  const plan::CarryPlanLayout layout = carry_plan::carry_plan_launch(
      masks, slots, widths, each, tokens, inner, launch.dv, -1, density, workspace, d, !planned);

  a.values = static_cast<const std::uint16_t*>(values.data_ptr());
  a.num = static_cast<float*>(num.data_ptr());
  a.den = static_cast<float*>(den.data_ptr());
  a.workspace = static_cast<const std::uint8_t*>(workspace.data_ptr());
  for (int s = 0; s < plan::kPlanLevelSides; ++s) a.region[s] = layout.region[s];
  a.tokens = tokens;
  a.words = layout.words;
  a.levels = levels;
  a.read_heads = group;
  a.write_heads = static_cast<int>(write_heads);
  a.batch = static_cast<int>(batch);
  a.dv = static_cast<int>(dv);
  a.windows = static_cast<int>(launch.windows);
  a.boxes = static_cast<int>(launch.ctas_per_head);
  a.slices = launch.slices;
  STD_TORCH_CHECK(launch.windows == (tokens + launch.window - 1) / launch.window,
                  "carry's windows are the descriptor's tokens'");
  const std::int64_t ctas = static_cast<std::int64_t>(a.slices) * batch * write_heads * a.boxes;
  STD_TORCH_CHECK(ctas >= 1 && ctas < (std::int64_t{1} << 31), "carry's grid is 1 to 2^31 CTAs");
  if (dump.has_value()) {
    check_operand(*dump, Dtype::Byte, device, "carry's dump");
    STD_TORCH_CHECK(dump->dim() == 3 && dump->size(0) == ctas && dump->size(1) == detail::kDumps
                        && reinterpret_cast<std::uintptr_t>(dump->data_ptr()) % 16 == 0,
                    "carry's dump is uint8 [CTAs, 3 rings and the image, bytes], 16-byte aligned");
    a.dump = static_cast<std::uint8_t*>(dump->data_ptr());
    a.dump_bytes = dump->size(2);
  }

  const Card& card = card_of(device);
  const DeviceGuard guard(device);
  STD_TORCH_CHECK(arm.levels == levels, "carry's call has ", levels,
                  " levels; the descriptor's arm serves ", arm.levels);
  arm_switch<CarryArmSet>(
      {{arm.levels, arm.share, arm.window, arm.state, arm.stamp}}, [&](auto built) {
        constexpr int kLevels = decltype(built)::values[0], kShare = decltype(built)::values[1];
        constexpr int kWindow = decltype(built)::values[2], kState = decltype(built)::values[3];
        constexpr int kStamp = decltype(built)::values[4];
        const cudaError_t launched = host::launch_arm<kLevels, kShare, kWindow, kState, kStamp>(
            card, a, static_cast<int>(ctas), current_stream());
        FSLA_CUDA_CHECK(launched);
      });
}

}  // namespace

void carry(const std::vector<Tensor>& masks, const std::vector<int64_t>& slots,
           const std::vector<Tensor>& read_rows, const std::vector<Tensor>& write_rows,
           const std::vector<Tensor>& write_scales, const std::vector<int64_t>& widths,
           const Tensor& values, const Tensor& density, int64_t inner,
           const std::vector<int64_t>& order, const std::optional<Tensor>& state_in,
           const std::optional<Tensor>& state_out, Tensor& workspace, Tensor& num, Tensor& den,
           const std::vector<int64_t>& descriptor, const std::optional<Tensor>& dump) {
  check_arch_table();
  call(masks, slots, read_rows, write_rows, write_scales, widths, values, density, inner, order,
       state_in, state_out, workspace, num, den, descriptor, dump, false);
}

void carry_launch(const std::vector<Tensor>& masks, const std::vector<int64_t>& slots,
                  const std::vector<Tensor>& read_rows, const std::vector<Tensor>& write_rows,
                  const std::vector<Tensor>& write_scales, const std::vector<int64_t>& widths,
                  const Tensor& values, const Tensor& density, int64_t inner,
                  const std::vector<int64_t>& order, const std::optional<Tensor>& state_in,
                  const std::optional<Tensor>& state_out, Tensor& workspace, Tensor& num,
                  Tensor& den, const std::vector<int64_t>& descriptor,
                  const std::optional<Tensor>& dump) {
  check_arch_table();
  call(masks, slots, read_rows, write_rows, write_scales, widths, values, density, inner, order,
       state_in, state_out, workspace, num, den, descriptor, dump, true);
}

}  // namespace carry
}  // namespace fsla
