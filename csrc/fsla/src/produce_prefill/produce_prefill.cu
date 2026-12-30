// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The compiled producer arms and the launch decisions of a call (docs/specs/kernels/producer/blackwell.md).
#include "produce_prefill/api.cuh"

#include <algorithm>
#include <limits>

#include "common/arch_runtime.cuh"
#include "common/select.cuh"
#include "common/tensor_map.cuh"
#include "plan/environment.h"
#include "common/produce/operands.cuh"
#include "common/arm_switch.cuh"
#include "produce_prefill/blackwell/launch.cuh"
#include "produce_prefill/blackwell/storage.cuh"
#include "produce_prefill_selection.inc"

namespace fsla::produce_prefill {

FSLA_DEFINE_ARM_SET(ProducePrefillArmSet, PRODUCE_PREFILL);

std::vector<std::vector<std::int64_t>> arms() { return ProducePrefillArmSet::rows(); }

namespace {

using I64 = std::int64_t;
using blackwell::Layout;
using produce::aligned;
using produce::operand;
using produce::OperandRanges;
//: FIXED by the physical routing extent and the token-packed masks.
constexpr int kRowTokens = Layout::kRowTokens, kWordTokens = 32;

//: The byte of a level-side with no mask: its logical over its aligned width (docs/specs/interface/density.md).
std::uint8_t declared(I64 width) {
  const I64 total = aligned(width);
  return static_cast<std::uint8_t>(std::clamp<I64>((2 * 256 * width + total) / (2 * total), 1, 256)
                                   - 1);
}

//: The maps of a weights tensor `[heads, columns, hidden]`, a box of 8 << k columns each.
void encode_weights(CUtensorMap* maps, const Tensor& weights, I64 heads, I64 columns, I64 hidden) {
  for (int k = 0; k < blackwell::kBoxes; ++k)
    encode_map_3d(maps + k, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, sizeof(__nv_bfloat16),
                  const_cast<void*>(weights.const_data_ptr()), hidden, columns, heads,
                  Layout::kStageK, Layout::kColumnGranule << k, CU_TENSOR_MAP_SWIZZLE_128B);
}
}  // namespace

void run(Tensor x, Tensor route_W, std::optional<Tensor> route_bias, Tensor gain_bias, Tensor v_W,
         std::vector<Tensor> digits, std::vector<Tensor> scales, std::vector<Tensor> masks,
         Tensor values, Tensor density, Tensor counts, std::vector<Tensor> lo,
         std::optional<Tensor> gains, std::optional<Tensor> maxima, std::vector<I64> widths,
         std::vector<I64> codes, std::vector<I64> gain_slots, std::vector<I64> descriptor) {
  const auto device = check_arch_table(x, "the producer's hidden states");
  const DeviceGuard guard(device);
  const auto& card = card_of(device);
  const auto checked = produce::checked_routing(x, route_W, route_bias, gain_bias, v_W, widths,
                                                codes, gain_slots, device);
  const auto& [call, row_widths, target, gain_slot, rows, gain_count, routing, input] = checked;
  const I64 batch = x.size(0), input_tokens = x.size(1), hidden = call.hidden,
            heads = call.write_heads;
  const I64 levels = static_cast<I64>(widths.size()), terms = call.read_terms, channels = call.d_v;
  const bool with_lo = !lo.empty();
  const auto planned =
      plan::select_produce_prefill(descriptor, device, call, input_tokens, with_lo);
  blackwell::Arguments args{};
  const I64 sides = terms + 1;
  std::copy_n(gain_slot, sides, args.gain_slot);
  std::copy_n(target, rows, args.target);
  int row_index = 0;
  for (I64 side = 0; side < sides; ++side) {
    for (I64 level = 0; level < levels; ++level) {
      const bool tied = codes[side * levels + level] == produce::kTied;
      const int row = tied ? static_cast<int>(level) : row_index++;
      args.declared[side][level] = declared(widths[level]);
      args.count_row[side][level] =
          target[row].masked ? static_cast<std::uint8_t>(row) : blackwell::kNoCount;
    }
  }
  STD_TORCH_CHECK(
      static_cast<I64>(lo.size()) == (with_lo ? 2 * levels : 0) && gains.has_value() == with_lo
          && maxima.has_value() == with_lo,
      "the producer's lo planes, gains and maxima must match the descriptor's residues");
  //: The descriptor and hidden map describe the input. Output planes share the requested stride.
  const I64 tokens = values.dim() == 4 ? values.size(1) : 0;
  STD_TORCH_CHECK(
      tokens == input_tokens
          || (tokens == Layout::tiled_tokens(input_tokens)
              && tokens <= std::numeric_limits<std::int32_t>::max()),
      "the producer's output length must match the input or fill its last prefill tile");
  operand(values, device, Dtype::BFloat16, {batch, tokens, heads, channels},
          "the producer's values");
  operand(density, device, Dtype::Byte, {batch, heads, sides, levels}, "the producer's density",
          alignof(std::uint8_t));
  operand(counts, device, Dtype::Long, {batch, heads, rows + 1}, "the producer's counts",
          alignof(std::uint64_t));
  const I64 tiles = (tokens + kRowTokens - 1) / kRowTokens;
  const I64 words = (tokens + kWordTokens - 1) / kWordTokens;
  STD_TORCH_CHECK(
      static_cast<I64>(digits.size()) == 2 * levels && static_cast<I64>(scales.size()) == 2 * levels
          && static_cast<I64>(masks.size()) == 2 * levels,
      "the producer takes a write and a read plane per level of digits, scales and masks");
  for (I64 level = 0; level < levels; ++level) {
    const int width = aligned(widths[level]);
    args.aligned[level] = static_cast<std::uint16_t>(width);
    auto& planes = args.level[level];
    for (int read = 0; read < 2; ++read) {
      const I64 held = read ? heads * terms : heads;
      const I64 rows_shape[] = {batch, held, tiles * kRowTokens, width};
      operand(digits[2 * level + read], device, Dtype::Byte, rows_shape, "the producer's rows",
              kRoutingAlignment);
      operand(scales[2 * level + read], device, Dtype::Float, {batch, held, tokens},
              "the producer's scales");
      planes.digits[read] = digits[2 * level + read].mutable_data_ptr<std::uint8_t>();
      planes.scale[read] = scales[2 * level + read].mutable_data_ptr<float>();
      const auto& mask = masks[2 * level + read];
      if (mask.numel() != 0) {
        if (read) {
          operand(mask, device, Dtype::Int, {terms, batch, heads, words, width},
                  "the producer's read masks");
        } else {
          operand(mask, device, Dtype::Int, {batch, heads, words, width},
                  "the producer's write mask");
        }
        planes.mask[read] = reinterpret_cast<std::uint32_t*>(mask.mutable_data_ptr<std::int32_t>());
      }
      if (with_lo) {
        operand(lo[2 * level + read], device, Dtype::Byte, rows_shape, "the producer's lo plane",
                kRoutingAlignment);
        planes.lo[read] =
            reinterpret_cast<std::int8_t*>(lo[2 * level + read].mutable_data_ptr<std::uint8_t>());
      }
    }
  }
  for (int row = 0; row < rows; ++row) {
    const auto& destination = args.target[row];
    STD_TORCH_CHECK(
        !destination.masked || args.level[destination.level].mask[destination.side != 0] != nullptr,
        "a level that can make zeros takes its mask");
  }
  if (with_lo) {
    args.maximum_count = checked.maximum_slots(args.maximum_slot);
    operand(*gains, device, Dtype::Float, {batch, heads, gain_count, tokens},
            "the producer's gains");
    operand(*maxima, device, Dtype::Float, {batch, heads, args.maximum_count, tokens},
            "the producer's maxima", alignof(float));
  }

  OperandRanges storage;
  storage.add_hidden(x, input);
  storage.add(route_W, false);
  if (route_bias) storage.add(*route_bias, false, alignof(float));
  storage.add(gain_bias, false, alignof(float));
  storage.add(v_W, false);
  storage.add(values, true);
  storage.add(density, true);
  storage.add(counts, true);
  if (gains) storage.add(*gains, true);
  if (maxima) storage.add(*maxima, true);
  for (const auto* planes : {&digits, &scales, &masks, &lo})
    for (const auto& plane : *planes) storage.add(plane, true);

  const auto stream = current_stream(device);
  args.layout = Layout::cut(row_widths, rows, gain_count, static_cast<int>(channels));
  for (int r = 0; r < args.layout.rows; ++r) {
    const auto& row = args.layout.row[r];
    if (row.slot != Layout::kInPlace && row.width % Layout::kChunk != 0)
      args.partial[row.tile] = true;
  }
  args.route_bias = route_bias ? route_bias->const_data_ptr<float>() : nullptr;
  args.gain_bias = gain_bias.const_data_ptr<float>();
  args.values = static_cast<__nv_bfloat16*>(values.mutable_data_ptr());
  args.gains = with_lo ? gains->mutable_data_ptr<float>() : nullptr;
  args.maxima = with_lo ? maxima->mutable_data_ptr<float>() : nullptr;
  args.counts = reinterpret_cast<std::uint64_t*>(counts.mutable_data_ptr<I64>());
  args.density = density.mutable_data_ptr<std::uint8_t>();
  args.batch = static_cast<int>(batch);
  args.heads = static_cast<int>(heads);
  args.tokens = static_cast<int>(tokens);
  args.input_tokens = static_cast<int>(input_tokens);
  args.hidden = static_cast<int>(hidden);
  args.channels = static_cast<int>(channels);
  args.terms = static_cast<int>(terms);
  args.levels = static_cast<int>(levels);
  args.routing_columns = static_cast<int>(routing);
  args.stages = Layout::stages(args.hidden);
  const I64 blocks = (tokens + Layout::kBlockTokens - 1) / Layout::kBlockTokens;
  args.blocks = static_cast<int>(Layout::blocks_a_step(planned.sm_count, batch * heads, blocks));
  args.pairs = static_cast<int>((blocks + args.blocks - 1) / args.blocks);
  const I64 runs = Layout::runs(planned.sm_count, batch * heads, args.pairs);
  args.run_pairs = static_cast<int>(args.pairs / runs);
  args.long_runs = static_cast<int>(args.pairs % runs);
  const I64 ctas = batch * runs * heads;
  STD_TORCH_CHECK(ctas <= std::numeric_limits<int>::max(),
                  "the producer's grid exceeds the device X dimension");
  args.ctas = static_cast<std::uint64_t>(ctas);
  args.run = blackwell::Divisor::of(static_cast<unsigned>(runs));
  //: A plane's lines, words and elements are indexed in 32 bits.
  const I64 widest = *std::max_element(args.aligned, args.aligned + levels);
  STD_TORCH_CHECK(Layout::planes_fit(batch * heads, terms, tokens, widest, channels, gain_count),
                  "a plane of the producer's call passes a 32-bit index");
  encode_map_3d(&args.maps.hidden, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, sizeof(__nv_bfloat16),
                const_cast<void*>(x.const_data_ptr()), hidden, input_tokens, batch, Layout::kStageK,
                args.blocks * Layout::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_128B, 1, input.pitch);
  encode_weights(args.maps.weights + Layout::kRouting * blackwell::kBoxes, route_W, heads,
                 routing + gain_count, hidden);
  encode_weights(args.maps.weights + Layout::kValues * blackwell::kBoxes, v_W, heads, channels,
                 hidden);

  build_switch(card, [&](auto build) {
    using Bt = decltype(build);
    const int ring =
        Layout::ring(blackwell::Storage<Bt>::kStageBytes / args.layout.slot_bytes(args.blocks));
    STD_TORCH_CHECK(ring >= Layout::kMinRing, "the producer's stages do not fit the card");
    args.ring = ring;
    const I64 weights =
        (routing + gain_count + channels) * hidden * static_cast<I64>(sizeof(__nv_bfloat16));
    args.head_group = static_cast<int>(Layout::head_group(planned.l2_bytes, weights, heads));
    const unsigned group = static_cast<unsigned>(args.head_group);
    const unsigned rest = static_cast<unsigned>(heads) % group;
    args.group = blackwell::Divisor::of(group);
    args.last = blackwell::Divisor::of(rest ? rest : group);
    args.full = blackwell::Divisor::of(static_cast<unsigned>(batch) * args.run.value * group);
  });
  //: Each writer's counters and join start at zero on the launch stream.
  FSLA_CUDA_CHECK(cudaMemsetAsync(args.counts, 0, counts.numel() * sizeof(std::uint64_t), stream));
  arm_switch<ProducePrefillArmSet>({planned.residues}, [&](auto key) {
    using Row = decltype(key);
    FSLA_CUDA_CHECK(
        (blackwell::launch_arm<Row::values[0]>(args, static_cast<unsigned>(args.ctas), stream)));
  });
}

}  // namespace fsla::produce_prefill
