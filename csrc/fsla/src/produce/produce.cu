// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The compiled producer arms and the launch decisions of a call (docs/specs/kernels/producer/blackwell.md).
#include "produce/api.cuh"

#include <algorithm>
#include <limits>

#include "common/arch_runtime.cuh"
#include "common/select.cuh"
#include "common/tensor_map.cuh"
#include "plan/environment.h"
#include "plan/produce_layout.h"

#include "common/arm_switch.cuh"
#include "produce/blackwell/decode.cuh"
#include "produce/blackwell/launch.cuh"
#include "produce/blackwell/storage.cuh"
#include "produce_selection.inc"

namespace fsla::produce {

FSLA_DEFINE_ARM_SET(ProduceArmSet, PRODUCE);

std::vector<std::vector<std::int64_t>> arms() { return ProduceArmSet::rows(); }

namespace {

using I64 = std::int64_t;
using blackwell::Layout;
//: FIXED by the tile-major routing contract and the token-packed masks.
constexpr int kRowTokens = Layout::kRowTokens, kDigits = 16, kWordTokens = 32;
constexpr int kTied = -1;

//: An operand's base is aligned to what reads it: 16 bytes for a plane's lines and a tile copy's source, an element
//: for a bias, which a head block's slice starts anywhere on.
void operand(const Tensor& tensor, int device, Dtype dtype, Shape expected, const char* name,
             std::size_t alignment = alignof(uint4)) {
  check_operand(tensor, dtype, device, name);
  const auto dims = tensor.sizes();
  STD_TORCH_CHECK(
      dims.size() == expected.size() && std::equal(dims.begin(), dims.end(), expected.begin()),
      name, " needs ", shape(expected), ", got ", shape(dims));
  STD_TORCH_CHECK(reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr()) % alignment == 0, name,
                  " requires a base aligned to ", alignment, " bytes");
}

//: Contiguous views can start inside another operand, even across dtypes. Read-only inputs may
//: share storage. Each output must be disjoint from all inputs and every earlier output.
struct OperandRanges {
  struct Range {
    std::uintptr_t start;
    std::size_t bytes;
  };

  //: FIXED by five inputs, values, density, counts, gains and four pairs of planes per level.
  Range ranges[5 + 4 + 4 * 2 * Layout::kMaxLevels];
  int used = 0;

  void add(const Tensor& tensor, bool writable, std::size_t alignment = 1) {
    const auto elements = tensor.numel();
    if (elements == 0) return;
    const auto address = reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr());
    const auto prefix = address % alignment;
    const Range next{address - prefix,
                     static_cast<std::size_t>(elements) * tensor.element_size() + prefix};
    if (writable) {
      for (int i = 0; i < used; ++i) {
        const auto& other = ranges[i];
        const bool apart = next.start < other.start ? other.start - next.start >= next.bytes
                                                    : next.start - other.start >= other.bytes;
        STD_TORCH_CHECK(apart, "producer writable storage overlaps another operand");
      }
    }
    ranges[used++] = next;
  }
};

//: A level's aligned width: the next power of two at or above 16.
int aligned(I64 width) {
  int out = kDigits;
  while (out < width) out *= 2;
  return out;
}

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
         std::optional<Tensor> gains, std::vector<I64> widths, std::vector<I64> codes,
         std::vector<I64> gain_slots, std::vector<I64> descriptor) {
  check_arch_table();
  STD_TORCH_CHECK(x.is_cuda(), "the producer's hidden states must be CUDA");
  const auto device = x.get_device_index();
  const DeviceGuard guard(device);
  const auto& card = card_of(device);
  STD_TORCH_CHECK(x.dim() == 3 && route_W.dim() == 3 && v_W.dim() == 2,
                  "the producer takes x [B, T, hidden], route_W [H, columns, hidden] and v_W "
                  "[H d_v, hidden]");
  const I64 batch = x.size(0), input_tokens = x.size(1), hidden = x.size(2),
            heads = route_W.size(0);
  const I64 levels = static_cast<I64>(widths.size());
  STD_TORCH_CHECK(levels >= 1 && levels <= Layout::kMaxLevels && codes.size() % levels == 0,
                  "the producer takes one to four levels and a solve code a side and level");
  for (const I64 width : widths)
    STD_TORCH_CHECK(width >= 1 && width <= Layout::kTileColumns,
                    "the producer's level width is 1 to 256, got ", width);
  const I64 sides = static_cast<I64>(codes.size()) / levels, terms = sides - 1;
  STD_TORCH_CHECK(
      terms >= 1 && terms <= Layout::kMaxTerms && static_cast<I64>(gain_slots.size()) == sides,
      "the producer takes 1 to 16 read terms and a gain slot a side");
  STD_TORCH_CHECK(heads >= 1 && v_W.size(0) % heads == 0, "v_W holds a whole d_v a write head");
  const I64 channels = v_W.size(0) / heads;
  STD_TORCH_CHECK(channels % 2 == 0 && channels >= 2 && channels <= Layout::kTileColumns,
                  "the producer's value channels are even and at most 256, got ", channels);
  STD_TORCH_CHECK(hidden >= Layout::kColumnGranule && hidden % Layout::kColumnGranule == 0,
                  "the producer's hidden width is a multiple of 8, at least 8, got ", hidden);

  blackwell::Arguments args{};
  const bool with_lo = !lo.empty();
  plan::ProduceCall call{widths,
                         terms,
                         heads,
                         hidden,
                         channels,
                         input_tokens,
                         batch * heads * terms,
                         {false, false, false},
                         false,
                         with_lo};
  int row_widths[Layout::kMaxRows];
  int rows = 0, gain_count = 0;
  I64 routing = 0;
  for (I64 side = 0; side < sides; ++side) {
    for (I64 level = 0; level < levels; ++level) {
      const I64 code = codes[side * levels + level];
      const I64 solve = code == kTied ? codes[level] : code;
      STD_TORCH_CHECK(
          solve >= blackwell::kSoftmax && solve <= blackwell::kSparsemax
              && (code != kTied || side != 0),
          "the producer solves softmax and entmax at 1.5 and 2; a read level may be tied");
      const bool masked = solve != blackwell::kSoftmax;
      args.declared[side][level] = declared(widths[level]);
      args.count_row[side][level] =
          !masked ? blackwell::kNoCount : static_cast<std::uint8_t>(code == kTied ? level : rows);
      if (code == kTied) {
        call.tied = true;
        args.target[level].tied |= 1u << (side - 1);
        continue;
      }
      call.solves[solve] = true;
      args.target[rows] = {0, static_cast<std::uint8_t>(level), static_cast<std::uint8_t>(side),
                           static_cast<std::uint8_t>(solve), masked};
      row_widths[rows++] = static_cast<int>(widths[level]);
      routing += widths[level];
    }
    const I64 slot = gain_slots[side];
    STD_TORCH_CHECK(slot == -1 || slot == gain_count,
                    "the gain columns follow the routing columns in write then read-term order");
    args.gain_slot[side] = static_cast<std::int8_t>(slot);
    gain_count += slot >= 0;
  }
  const auto planned = plan::select_produce(descriptor, device, call);
  const bool decode = planned.mode == plan::kProduceDecode;
  STD_TORCH_CHECK(
      static_cast<I64>(lo.size()) == (with_lo ? 2 * levels : 0) && gains.has_value() == with_lo,
      "the producer's lo planes and gains must match the descriptor's residues");
  STD_TORCH_CHECK(!decode || (input_tokens == 1 && !with_lo),
                  "a decode call of the producer is one token a sequence and writes no lo plane");

  //: The descriptor and hidden map describe the input. Output planes share the requested stride.
  const I64 tokens = values.dim() == 4 ? values.size(1) : 0;
  STD_TORCH_CHECK(
      tokens == input_tokens
          || (!decode && tokens == Layout::tiled_tokens(input_tokens)
              && tokens <= std::numeric_limits<std::int32_t>::max()),
      "the producer's output length must match the input or fill its last prefill tile");
  operand(x, device, Dtype::BFloat16, {batch, input_tokens, hidden},
          "the producer's hidden states");
  operand(route_W, device, Dtype::BFloat16, {heads, routing + gain_count, hidden},
          "the producer's routing weights");
  operand(v_W, device, Dtype::BFloat16, {heads * channels, hidden}, "the producer's value weights");
  operand(gain_bias, device, Dtype::Float, {heads, gain_count}, "the producer's gain bias",
          alignof(float));
  if (route_bias)
    operand(*route_bias, device, Dtype::Float, {heads, routing}, "the producer's routing bias",
            alignof(float));
  operand(values, device, Dtype::BFloat16, {batch, tokens, heads, channels},
          "the producer's values");
  I64 lines = kRowTokens;
  if (decode) {
    lines = input_tokens;
    STD_TORCH_CHECK(density.numel() == 0 && counts.numel() == 0,
                    "a decode call of the producer makes no density and takes no counts");
  } else {
    operand(density, device, Dtype::Byte, {sides, levels}, "the producer's density");
    operand(counts, device, Dtype::Long, {rows + 1}, "the producer's counts");
  }
  const I64 tiles = (tokens + lines - 1) / lines;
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
      const I64 rows_shape[] = {batch, held, tiles, width / kDigits, lines, kDigits};
      operand(digits[2 * level + read], device, Dtype::Byte, rows_shape, "the producer's rows");
      operand(scales[2 * level + read], device, Dtype::Float, {batch, held, tokens},
              "the producer's scales");
      planes.digits[read] = digits[2 * level + read].mutable_data_ptr<std::uint8_t>();
      planes.scale[read] = scales[2 * level + read].mutable_data_ptr<float>();
      const auto& mask = masks[2 * level + read];
      STD_TORCH_CHECK(!decode || mask.numel() == 0, "a decode call of the producer makes no mask");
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
        operand(lo[2 * level + read], device, Dtype::Byte, rows_shape, "the producer's lo plane");
        planes.lo[read] =
            reinterpret_cast<std::int8_t*>(lo[2 * level + read].mutable_data_ptr<std::uint8_t>());
      }
    }
  }
  for (int row = 0; row < rows; ++row) {
    const auto& target = args.target[row];
    STD_TORCH_CHECK(
        decode || !target.masked || args.level[target.level].mask[target.side != 0] != nullptr,
        "a level that can make zeros takes its mask");
  }
  if (with_lo)
    operand(*gains, device, Dtype::Float, {batch, heads, gain_count, tokens},
            "the producer's gains");

  OperandRanges storage;
  storage.add(x, false);
  storage.add(route_W, false);
  //: Decode's bias maps read the leading floats back to the aligned origin. Prefill uses scalar reads.
  const auto bias_alignment =
      planned.mode == plan::kProduceDecode ? alignof(uint4) : alignof(float);
  if (route_bias) storage.add(*route_bias, false, bias_alignment);
  storage.add(gain_bias, false, bias_alignment);
  storage.add(v_W, false);
  storage.add(values, true);
  storage.add(density, true);
  storage.add(counts, true);
  if (gains) storage.add(*gains, true);
  for (const auto* planes : {&digits, &scales, &masks, &lo})
    for (const auto& plane : *planes) storage.add(plane, true);

  const auto stream = current_stream(device);
  if (decode) {
    //: A decode call: its head's rows and value octets as units, cut into tiles a CTA each.
    using F = blackwell::DecodeForm;
    blackwell::DecodeArguments to{};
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
                | (static_cast<std::uint32_t>(column + done * F::kOctet)
                   << Layout::kCopyColumnShift);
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
      const auto& target = args.target[row];
      auto& unit = to.unit[units++];
      unit.source = static_cast<std::uint16_t>(source);
      unit.width = static_cast<std::uint16_t>(row_widths[row]);
      unit.kind = target.code;
      unit.level = target.level;
      //: The row's planes: its own side's, then each read term's tied to it.
      unit.side[unit.outputs++] = target.side;
      for (int term = 0; term < static_cast<int>(terms); ++term)
        if ((target.tied >> term) & 1u)
          unit.side[unit.outputs++] = static_cast<std::uint8_t>(1 + term);
      for (int output = 0; output < unit.outputs; ++output) {
        unit.gain[output] = target.level == 0 ? args.gain_slot[unit.side[output]] : std::int8_t{-1};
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
    for (I64 level = 0; level < levels; ++level) {
      to.level[level] = args.level[level];
      to.aligned[level] = args.aligned[level];
    }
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
      bytes =
          (Layout::rounded(columns, F::kOctet) + F::kBiasGroup) * static_cast<int>(sizeof(float));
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
    const auto encode = [&](CUtensorMap* map, const Tensor& tensor, I64 outer, I64 inner, int box) {
      const std::int64_t dims[4] = {wide ? stage : hidden, wide ? hidden / stage : 1, inner, outer};
      const std::int64_t strides[3] = {wide ? stage * element : row, row, inner * row};
      const int boxes[4] = {static_cast<int>(stage), to.stride, box, 1};
      encode_map_4d(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                    const_cast<void*>(tensor.const_data_ptr()), dims, strides, boxes,
                    CU_TENSOR_MAP_SWIZZLE_128B);
    };
    encode(&to.maps.states, x, 1, batch, F::kSequences);
    for (int box = 0; box < F::kBoxes; ++box) {
      encode(&to.maps.weights[Layout::kRouting * F::kBoxes + box], route_W, heads,
             routing + gain_count, F::kOctet << box);
      encode(&to.maps.weights[Layout::kValues * F::kBoxes + box], v_W, heads, channels,
             F::kOctet << box);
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
    const I64 octets = *std::max_element(args.aligned, args.aligned + levels) / F::kOctet;
    STD_TORCH_CHECK(planes * octets - 1 <= std::numeric_limits<std::uint32_t>::max()
                        && batch * heads * channels <= std::numeric_limits<std::int32_t>::max(),
                    "a plane of the producer's decode call passes a 32-bit index");
    arm_switch<ProduceArmSet>({planned.residues, planned.decode, planned.stamp}, [&](auto key) {
      using Row = decltype(key);
      if constexpr (Row::values[1] != 0) {
        FSLA_CUDA_CHECK((blackwell::launch_arm<Row::values[0], Row::values[1], Row::values[2]>(
            to, static_cast<unsigned>(ctas), stream)));
      }
    });
    return;
  }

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
  args.planes = static_cast<std::uint64_t>(batch) * heads * tokens;
  args.run = blackwell::Divisor::of(static_cast<unsigned>(runs));
  //: A plane's lines, words and elements are indexed in 32 bits.
  const I64 widest = *std::max_element(args.aligned, args.aligned + levels);
  STD_TORCH_CHECK(batch * heads * terms
                              * std::max(tiles * (widest / kDigits) * kRowTokens,
                                         std::max(words * widest, tokens))
                          <= std::numeric_limits<std::uint32_t>::max()
                      && batch * tokens * heads * std::max<I64>(channels / 2, gain_count)
                             <= std::numeric_limits<std::uint32_t>::max(),
                  "a plane of the producer's call passes a 32-bit index");
  encode_map_3d(&args.maps.hidden, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, sizeof(__nv_bfloat16),
                const_cast<void*>(x.const_data_ptr()), hidden, input_tokens, batch, Layout::kStageK,
                args.blocks * Layout::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_128B);
  encode_weights(args.maps.weights[Layout::kRouting], route_W, heads, routing + gain_count, hidden);
  encode_weights(args.maps.weights[Layout::kValues], v_W, heads, channels, hidden);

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
  //: the launch's counters start at zero: the density's counts and the join, zeroed on the launch's own stream
  FSLA_CUDA_CHECK(cudaMemsetAsync(args.counts, 0, (rows + 1) * sizeof(std::uint64_t), stream));
  arm_switch<ProduceArmSet>({planned.residues, planned.decode, planned.stamp}, [&](auto key) {
    using Row = decltype(key);
    if constexpr (Row::values[1] == 0) {
      FSLA_CUDA_CHECK((blackwell::launch_arm<Row::values[0], Row::values[1], Row::values[2]>(
          args, static_cast<unsigned>(args.ctas), stream)));
    }
  });
}

}  // namespace fsla::produce
