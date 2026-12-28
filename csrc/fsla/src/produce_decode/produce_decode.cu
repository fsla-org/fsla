// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The compiled producer arms and the launch decisions of a call (docs/specs/kernels/producer/blackwell.md).
#include "produce_decode/api.cuh"

#include <algorithm>
#include <limits>

#include "common/arch_runtime.cuh"
#include "common/select.cuh"
#include "common/tensor_map.cuh"
#include "plan/environment.h"
#include "common/produce/operands.cuh"
#include "common/arm_switch.cuh"
#include "produce_decode/blackwell/launch.cuh"
#include "produce_decode/blackwell/storage.cuh"
#include "produce_decode_selection.inc"

namespace fsla::produce_decode {

FSLA_DEFINE_ARM_SET(ProduceDecodeArmSet, PRODUCE_DECODE);

std::vector<std::vector<std::int64_t>> arms() { return ProduceDecodeArmSet::rows(); }

namespace {

using I64 = std::int64_t;
using blackwell::Layout;
using produce::aligned;
using produce::operand;
using produce::OperandRanges;
}  // namespace

void run(Tensor x, Tensor route_W, std::optional<Tensor> route_bias, Tensor gain_bias, Tensor v_W,
         std::vector<Tensor> digits, std::vector<Tensor> scales, Tensor values,
         std::vector<I64> widths, std::vector<I64> codes, std::vector<I64> gain_slots,
         std::vector<I64> descriptor) {
  check_arch_table();
  STD_TORCH_CHECK(x.is_cuda(), "the producer's hidden states must be CUDA");
  const auto device = x.get_device_index();
  const DeviceGuard guard(device);
  const auto& card = card_of(device);
  const auto checked = produce::checked_routing(x, route_W, route_bias, gain_bias, v_W, widths,
                                                codes, gain_slots, device);
  const auto& [call, row_widths, target, gain_slot, rows, gain_count, routing, input] = checked;
  const I64 batch = x.size(0), input_tokens = x.size(1), hidden = call.hidden,
            heads = call.write_heads;
  const I64 levels = static_cast<I64>(widths.size()), terms = call.read_terms, channels = call.d_v;
  STD_TORCH_CHECK(input_tokens == 1, "a decode call of the producer is one token a sequence");
  const auto planned = plan::select_produce_decode(descriptor, device, call);
  blackwell::DecodeArguments to{};
  operand(values, device, Dtype::BFloat16, {batch, 1, heads, channels}, "the producer's values");
  STD_TORCH_CHECK(
      static_cast<I64>(digits.size()) == 2 * levels
          && static_cast<I64>(scales.size()) == 2 * levels,
      "the decode producer takes a write and a read plane per level of digits and scales");
  for (I64 level = 0; level < levels; ++level) {
    const int width = aligned(widths[level]);
    to.aligned[level] = static_cast<std::uint16_t>(width);
    auto& planes = to.level[level];
    for (int read = 0; read < 2; ++read) {
      const I64 held = read ? heads * terms : heads;
      const I64 rows_shape[] = {batch, held, 1, width};
      operand(digits[2 * level + read], device, Dtype::Byte, rows_shape, "the producer's rows",
              kRoutingAlignment);
      operand(scales[2 * level + read], device, Dtype::Float, {batch, held, 1},
              "the producer's scales");
      planes.digits[read] = digits[2 * level + read].mutable_data_ptr<std::uint8_t>();
      planes.scale[read] = scales[2 * level + read].mutable_data_ptr<float>();
    }
  }
  OperandRanges storage;
  storage.add_hidden(x, input);
  storage.add(route_W, false);
  //: Decode's bias maps read the leading floats back to the aligned origin. Prefill uses scalar reads.
  constexpr auto bias_alignment = alignof(uint4);
  if (route_bias) storage.add(*route_bias, false, bias_alignment);
  storage.add(gain_bias, false, bias_alignment);
  storage.add(v_W, false);
  storage.add(values, true);
  for (const auto* planes : {&digits, &scales})
    for (const auto& plane : *planes) storage.add(plane, true);

  const auto stream = current_stream(device);
  //: A decode call: its head's rows and value octets as units, cut into tiles a CTA each.
  using F = blackwell::DecodeForm;
  int units = 0, source = 0;
  const int gain_octets = Layout::rounded(gain_count, F::kOctet) / F::kOctet;
  int widest = 0;
  //: A unit's passes of twelve octets: each pass's weight runs, its logits' or values' and its gains', as boxes of
  //: 8 << k columns at the pass's columns they land on.
  const auto shaped = [&](blackwell::DecodeUnit& unit, int tensor) {
    //: A row's totals reach its lanes of logits and the lanes that hold the head's gains.
    unit.reach = static_cast<std::uint8_t>(
        blackwell::decode_reach(std::max<int>(unit.logits, unit.gained ? gain_octets : 0)));
    unit.passes = static_cast<std::uint8_t>((unit.octets + F::kPassOctets - 1) / F::kPassOctets);
    widest = std::max<int>(widest, unit.octets);
    for (int pass = 0; pass < unit.passes; ++pass) {
      const int first = pass * F::kPassOctets;
      const int last = std::min<int>(unit.octets, first + F::kPassOctets);
      const auto run = [&](int from, int until, int column, int map) {
        int done = 0;
        for (int box = F::kBoxes - 1; box >= 0; --box) {
          if ((((until - from) >> box) & 1) == 0) continue;
          STD_TORCH_CHECK(unit.copies[pass] < F::kMaxCopies, "a decode pass takes six copies");
          unit.copy[pass][unit.copies[pass]++] =
              static_cast<std::uint32_t>((from - first + done) * F::kOctet)
              | (static_cast<std::uint32_t>(map * F::kBoxes + box) << Layout::kCopyMapShift)
              | (static_cast<std::uint32_t>(column + done * F::kOctet) << Layout::kCopyColumnShift);
          done += 1 << box;
        }
      };
      const int logits = std::min<int>(last, unit.logits);
      if (first < logits) run(first, logits, unit.source + first * F::kOctet, tensor);
      const int gains = std::max<int>(first, unit.logits);
      if (gains < last)
        run(gains, last, static_cast<int>(routing) + (gains - unit.logits) * F::kOctet,
            Layout::kRouting);
    }
  };
  for (int row = 0; row < rows; ++row) {
    const auto& destination = target[row];
    auto& unit = to.unit[units++];
    unit.source = static_cast<std::uint16_t>(source);
    unit.width = static_cast<std::uint16_t>(row_widths[row]);
    unit.kind = destination.code;
    unit.level = destination.level;
    //: The row's planes: its own side's, then each read term's tied to it.
    unit.side[unit.outputs++] = destination.side;
    for (int term = 0; term < static_cast<int>(terms); ++term)
      if ((destination.tied >> term) & 1u)
        unit.side[unit.outputs++] = static_cast<std::uint8_t>(1 + term);
    for (int output = 0; output < unit.outputs; ++output) {
      unit.gain[output] = destination.level == 0 ? gain_slot[unit.side[output]] : std::int8_t{-1};
      unit.gained |= unit.gain[output] >= 0;
    }
    unit.logits =
        static_cast<std::uint8_t>(Layout::rounded(row_widths[row], F::kOctet) / F::kOctet);
    unit.octets = static_cast<std::uint8_t>(unit.logits + (unit.gained ? gain_octets : 0));
    shaped(unit, Layout::kRouting);
    source += row_widths[row];
  }
  for (int channel = 0; channel < channels; channel += F::kValueColumns) {
    auto& unit = to.unit[units++];
    unit.source = static_cast<std::uint16_t>(channel);
    unit.width = static_cast<std::uint16_t>(std::min<I64>(F::kValueColumns, channels - channel));
    unit.kind = F::kValues;
    unit.logits = unit.octets =
        static_cast<std::uint8_t>(Layout::rounded(unit.width, F::kOctet) / F::kOctet);
    shaped(unit, Layout::kValues);
  }
  const I64 groups = (batch + F::kSequences - 1) / F::kSequences;
  const I64 cut = blackwell::decode_tiles(planned.sm_count, groups * heads, units);
  for (I64 tile = 0; tile <= cut; ++tile)
    to.first[tile] = static_cast<std::uint8_t>(tile * units / cut);
  const I64 ctas = groups * heads * cut;
  STD_TORCH_CHECK(ctas <= std::numeric_limits<int>::max(),
                  "the producer's grid exceeds the device X dimension");
  //: Only a whole number of stages can use the multi-stage view of the hidden dimension.
  const I64 stage = Layout::kStageK;
  const bool wide = hidden % stage == 0;
  to.stages = Layout::stages(static_cast<int>(hidden));
  //: A head slice starts on any float. The map starts on the preceding 16-byte boundary and each
  //: box includes its leading floats. A box past the end receives the map's zero fill.
  const auto bias_map = [bias_alignment](CUtensorMap* map, const Tensor& bias, int columns,
                                         int& start, int& bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(bias.const_data_ptr());
    const auto skip = address % bias_alignment;
    start = static_cast<int>(skip / sizeof(float));
    bytes = (Layout::rounded(columns, F::kOctet) + F::kBiasGroup) * static_cast<int>(sizeof(float));
    const I64 length = bias.numel() + start;
    STD_TORCH_CHECK(length <= std::numeric_limits<int>::max(),
                    "a decode bias passes a 32-bit coordinate");
    const I64 pitch =
        ((length * sizeof(float) + sizeof(uint4) - 1) / sizeof(uint4)) * sizeof(uint4);
    const std::int64_t dims[4] = {length, 1, 1, 1}, strides[3] = {pitch, pitch, pitch};
    const int boxes[4] = {bytes / static_cast<int>(sizeof(float)), 1, 1, 1};
    encode_map_4d(map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, reinterpret_cast<void*>(address - skip),
                  dims, strides, boxes, CU_TENSOR_MAP_SWIZZLE_NONE);
  };
  if (route_bias) {
    to.route_bias = route_bias->const_data_ptr<float>();
    const int width = *std::max_element(row_widths, row_widths + rows);
    bias_map(&to.maps.route_bias, *route_bias, std::min(width, F::kPassOctets * F::kOctet),
             to.route_start, to.route_bytes);
  }
  if (gain_count != 0)
    bias_map(&to.maps.gain_bias, gain_bias, gain_count, to.gain_start, to.gain_bytes);
  build_switch(card, [&](auto build) {
    blackwell::DecodeStorage<decltype(build)>::divide(to, widest, wide);
  });
  to.copies = (to.stages + to.stride - 1) / to.stride;
  to.step[0] = wide ? 0 : static_cast<int>(stage);
  to.step[1] = wide ? to.stride : 0;
  const I64 element = sizeof(__nv_bfloat16), row = hidden * element;
  const auto encode = [&](CUtensorMap* map, const Tensor& tensor, I64 outer, I64 inner, int box,
                          I64 pitch) {
    const std::int64_t dims[4] = {wide ? stage : hidden, wide ? hidden / stage : 1, inner, outer};
    const std::int64_t strides[3] = {wide ? stage * element : row, pitch, inner * pitch};
    const int boxes[4] = {static_cast<int>(stage), to.stride, box, 1};
    encode_map_4d(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, const_cast<void*>(tensor.const_data_ptr()),
                  dims, strides, boxes, CU_TENSOR_MAP_SWIZZLE_128B);
  };
  STD_TORCH_CHECK(batch <= Layout::kMaxMapStride / input.pitch,
                  "the decode producer requires a batch extent below 2^40 bytes");
  encode(&to.maps.states, x, 1, batch, F::kSequences, input.pitch);
  for (int box = 0; box < F::kBoxes; ++box) {
    encode(&to.maps.weights[Layout::kRouting * F::kBoxes + box], route_W, heads,
           routing + gain_count, F::kOctet << box, row);
    encode(&to.maps.weights[Layout::kValues * F::kBoxes + box], v_W, heads, channels,
           F::kOctet << box, row);
  }
  to.values = static_cast<__nv_bfloat16*>(values.mutable_data_ptr());
  to.per_tiles = blackwell::Divisor::of(static_cast<unsigned>(cut));
  to.per_heads = blackwell::Divisor::of(static_cast<unsigned>(heads));
  to.batch = static_cast<int>(batch);
  to.heads = static_cast<int>(heads);
  to.channels = static_cast<int>(channels);
  to.terms = static_cast<int>(terms);
  to.routing_columns = static_cast<int>(routing);
  to.gain_columns = gain_count;
  //: A plane's 8-byte word and a value's channel are indexed in 32 bits, the channel in a signed one.
  const I64 planes = batch * heads * terms;
  const I64 octets = *std::max_element(to.aligned, to.aligned + levels) / F::kOctet;
  STD_TORCH_CHECK(planes * octets - 1 <= std::numeric_limits<std::uint32_t>::max()
                      && batch * heads * channels <= std::numeric_limits<std::int32_t>::max(),
                  "a plane of the producer's decode call passes a 32-bit index");
  arm_switch<ProduceDecodeArmSet>({planned.stamp}, [&](auto key) {
    using Row = decltype(key);
    FSLA_CUDA_CHECK(
        (blackwell::launch_arm<Row::values[0]>(to, static_cast<unsigned>(ctas), stream)));
  });
}

}  // namespace fsla::produce_decode
