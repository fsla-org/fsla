// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#include "produce_prefill_backward/api.cuh"

#include <algorithm>
#include <array>

#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/produce/operands.cuh"
#include "common/tensor_map.cuh"
#include "plan/produce_prefill_backward/contract.h"
#include "plan/produce_prefill_backward_arms.h"
#include "produce_prefill_backward/blackwell/schedule.cuh"
#include "produce_prefill_backward/workspace_plan.h"
#include "produce_prefill_backward_selection.inc"
#include "produce_prefill_backward_bias_selection.inc"
#include "produce_prefill_backward_hidden_selection.inc"
#include "produce_prefill_backward_pack_selection.inc"
#include "produce_prefill_backward_weight_selection.inc"

namespace fsla::produce_prefill_backward {

FSLA_DEFINE_ARM_SET(ProducePrefillBackwardArmSet, PRODUCE_PREFILL_BACKWARD);
FSLA_DEFINE_ARM_SET(BiasSet, PRODUCE_PREFILL_BACKWARD_BIAS);
FSLA_DEFINE_ARM_SET(HiddenSet, PRODUCE_PREFILL_BACKWARD_HIDDEN);
FSLA_DEFINE_ARM_SET(PackSet, PRODUCE_PREFILL_BACKWARD_PACK);
FSLA_DEFINE_ARM_SET(WeightSet, PRODUCE_PREFILL_BACKWARD_WEIGHT);

std::vector<std::vector<std::int64_t>> arms() { return ProducePrefillBackwardArmSet::rows(); }

namespace {
using I64 = std::int64_t;
using Layout = plan::ProduceLayout;
using produce::operand;
namespace bw = blackwell;

struct Call {
  produce::Routing routing;
  I64 batch, heads, terms, levels, hidden, channels, tokens, logical, edges;
  WorkspacePlan::Geometry geometry;
  bool representable;
};

Call select_call(int device, const std::vector<I64>& widths, const std::vector<I64>& codes,
                 const std::vector<I64>& gain_slots, const std::vector<I64>& descriptor) {
  const auto facts = plan::checked_descriptor<plan::produce_prefill_backward::Kernel>(
      descriptor, device, "produce_prefill_backward");
  const auto [heads, terms, hidden, channels, count, levels, tokens, logical, edges, stated, solves,
              tied] = plan::producer_backward_call(facts);
  const I64 writers = count / terms, batch = writers / heads;

  STD_TORCH_CHECK(static_cast<I64>(widths.size()) == levels
                      && std::equal(widths.begin(), widths.end(), stated.begin()),
                  "producer backward widths disagree with the descriptor");
  auto routing =
      produce::routing_geometry(widths, codes, gain_slots, terms, heads, hidden, channels, count);
  const auto& solved = routing.call;
  STD_TORCH_CHECK(solved.solves[0] == solves[0] && solved.solves[1] == solves[1]
                      && solved.solves[2] == solves[2] && solved.tied == tied,
                  "producer backward solve codes disagree with the descriptor");

  const I64 columns = heads * (routing.routing + routing.gain_count), values = heads * channels;
  const I64 widest = produce::aligned(*std::max_element(widths.begin(), widths.end()));
  const auto panel =
      PanelLayout::of(batch, tokens, heads, routing.routing, routing.gain_count, edges);
  STD_TORCH_CHECK(batch > 0 && batch * heads * terms == count
                      && tokens == Layout::tiled_tokens(logical) && Layout::valid_hidden(hidden)
                      && channels % Layout::kColumnGranule == 0,
                  "producer backward requires its declared padded layout");
  const bool representable =
      batch <= INT32_MAX / tokens && Layout::hidden_stride_fits(logical, hidden)
      && (!(edges & PanelLayout::kHidden)
          || (Layout::hidden_stride_fits(columns, hidden)
              && Layout::hidden_stride_fits(values, hidden)))
      && Layout::planes_fit(writers, terms, tokens, widest, channels, routing.gain_count)
      && count <= UINT32_MAX / tokens && writers <= UINT32_MAX / tokens / (terms + 1)
      && WorkspacePlan::ceil(heads, bw::kGridYZ) <= bw::kGridYZ / Layout::kMaxRows
      && columns <= INT32_MAX - Layout::kStageK && values <= INT32_MAX - Layout::kStageK;
  const I64 sms = plan::device_facts(device).sms;
  return {routing,
          batch,
          heads,
          terms,
          levels,
          hidden,
          channels,
          tokens,
          logical,
          edges,
          {panel, hidden, columns, values, sms, edges},
          representable};
}

struct Ranges {
  struct Span {
    std::uintptr_t start, end;
  };

  std::vector<Span> spans;

  void add(const Tensor& tensor, bool writable, std::size_t extent = 0) {
    if (!tensor.numel()) return;
    const auto start = reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr());
    const auto size = static_cast<std::size_t>(tensor.numel());
    if (!extent) {
      STD_TORCH_CHECK(size <= (UINTPTR_MAX - start) / tensor.element_size(),
                      "producer backward operand exceeds its address range");
      extent = size * tensor.element_size();
    }
    STD_TORCH_CHECK(extent <= UINTPTR_MAX - start,
                    "producer backward operand exceeds its address range");
    const auto end = start + extent;
    if (writable)
      for (const auto& other : spans)
        STD_TORCH_CHECK(end <= other.start || other.end <= start,
                        "producer backward writable operand overlaps another operand");
    spans.push_back({start, end});
  }
};

I64 hidden_destination(const Tensor& dx, const Call& call, int device, Ranges& storage) {
  const I64 sequence = call.logical * call.hidden;
  const I64 stride = call.batch == 1 ? sequence : dx.stride(0);
  const auto shape = dx.sizes();
  STD_TORCH_CHECK(
      dx.is_cuda() && dx.get_device_index() == device && dx.scalar_type() == Dtype::Float
          && shape[0] == call.batch && shape[1] == call.logical && shape[2] == call.hidden
          && dx.stride(2) == 1 && (call.logical == 1 || dx.stride(1) == call.hidden)
          && stride >= sequence && reinterpret_cast<std::uintptr_t>(dx.const_data_ptr()) % 4 == 0
          && stride <= INT64_MAX / call.batch / sizeof(float),
      "producer backward dx needs disjoint FP32 batches and dense token rows matching x");
  storage.add(dx, true, ((call.batch - 1) * stride + sequence) * sizeof(float));
  return stride;
}

void map(CUtensorMap& dst, const void* data, I64 pitch, I64 rows, int height, I64 batches = 1,
         I64 batch_pitch = 0) {
  encode_map_3d(&dst, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(data), pitch, rows,
                batches, Layout::kStageK, height, CU_TENSOR_MAP_SWIZZLE_128B, 1, batch_pitch);
}

struct Launch {
  bw::Hidden hidden{};
  bw::Weight weight{};
  bw::Pack pack{};
  unsigned hidden_blocks = 0, weight_blocks = 0;
};

Launch projection(const Call& call, const WorkspacePlan& plan, PanelLayout::Range range,
                  const Tensor& x, I64 x_pitch, const Tensor& route, const Tensor& value,
                  const float* dv, const std::optional<Tensor>& dx, I64 dx_stride, float* dr,
                  float* dw, std::uint8_t* scratch) {
  Launch launch;
  auto& h = launch.hidden;
  auto& w = launch.weight;
  const auto rows = range.count * Layout::kRowTokens;
  const auto first = range.first * Layout::kRowTokens;
  const auto route_rows = call.geometry.route_rows, values = call.geometry.value_rows;
  const auto pitch = call.geometry.layout.pitch;
  if (plan.value.bytes) {
    const auto value_pitch = WorkspacePlan::ceil(values, Layout::kStepK) * Layout::kStepK;
    launch.pack = {dv,
                   reinterpret_cast<std::uint16_t*>(scratch + plan.value.offset),
                   static_cast<unsigned>(first),
                   static_cast<unsigned>(rows),
                   static_cast<unsigned>(values),
                   static_cast<unsigned>(value_pitch)};
  }
  const RowDivisor sequence = RowDivisor::of(call.tokens);
  const auto grid = WorkspacePlan::grid(call.geometry);
  const RowDivisor columns = RowDivisor::of(grid.columns);
  if (dx) {
    map(h.z, scratch, pitch, rows, Layout::kBlockTokens);
    map(h.route, route.const_data_ptr(), call.hidden, route_rows, Layout::kStageK);
    map(h.value, value.const_data_ptr(), call.hidden, values, Layout::kStageK);
    if (launch.pack.dst)
      map(h.packed_values, launch.pack.dst, launch.pack.pitch, rows, Layout::kBlockTokens);
    h.dv = dv;
    h.dx = dx->mutable_data_ptr<float>();
    h.batch_stride = dx_stride;
    h.columns = columns;
    h.sequence = sequence;
    h.first = first;
    h.rows = rows;
    h.logical = call.logical;
    h.hidden = call.hidden;
    h.values = values;
    h.route_stages = Layout::stages(route_rows);
    h.value_stages = Layout::stages(values);
    launch.hidden_blocks = grid.hidden(range.count);
  }
  if (dr || dw) {
    if (dr) map(w.z, scratch, pitch, rows, Layout::kStageK);
    if (dw && launch.pack.dst)
      map(w.packed_values, launch.pack.dst, launch.pack.pitch, rows, Layout::kStageK);
    map(w.x, x.const_data_ptr(), call.hidden, call.logical, Layout::kStageK, call.batch, x_pitch);
    w.dv = dv;
    w.route = dr;
    w.value = dw;
    w.slices = std::min(range.count, plan.value_slices);
    w.route_slices = std::min(range.count, plan.route_slices);
    w.route_partials = w.route_slices > 1
                           ? reinterpret_cast<float*>(scratch + plan.route_partials.offset)
                           : nullptr;
    w.value_partials =
        w.slices > 1 ? reinterpret_cast<float*>(scratch + plan.value_partials.offset) : nullptr;
    w.first_tile = range.first;
    w.tiles = range.count;
    w.hidden = call.hidden;
    w.routed = route_rows;
    w.values = values;
    w.sequence_tiles = RowDivisor::of(call.tokens / Layout::kRowTokens);
    w.columns = columns;
    w.route_tiles = grid.routes;
    const I64 value_tiles = grid.values;
    w.routing_tiles = RowDivisor::of(w.route_tiles ? w.route_tiles : 1);
    w.value_tiles = RowDivisor::of(value_tiles ? value_tiles : 1);
    w.slice_tiles = w.tiles / w.slices;
    w.extra_tiles = w.tiles % w.slices;
    w.route_slice_tiles = w.tiles / w.route_slices;
    w.route_extra_tiles = w.tiles % w.route_slices;
    launch.weight_blocks = grid.weights(w.route_slices, w.slices);
  }
  return launch;
}

float* output(const std::optional<Tensor>& tensor) {
  return tensor ? tensor->mutable_data_ptr<float>() : nullptr;
}

bool aligned_vector(const void* address) {
  return reinterpret_cast<std::uintptr_t>(address) % alignof(float4) == 0;
}
}  // namespace

std::vector<I64> bytes(I64 device, std::vector<I64> widths, std::vector<I64> codes,
                       std::vector<I64> gain_slots, std::vector<I64> descriptor,
                       std::optional<I64> allowance) {
  STD_TORCH_CHECK(device >= 0 && device <= INT32_MAX, "invalid producer backward device");
  const auto call = select_call(device, widths, codes, gain_slots, descriptor);
  const auto minimum =
      call.representable ? WorkspacePlan::select(call.geometry, std::nullopt) : std::nullopt;
  if (!allowance) {
    if (!minimum) return {};
    return {minimum->payload, minimum->alignment};
  }
  STD_TORCH_CHECK(minimum, "producer backward geometry exceeds its launch limits");
  const auto selected = WorkspacePlan::select(call.geometry, allowance);
  STD_TORCH_CHECK(selected, "producer backward workspace allowance below minimum");
  return {selected->payload, selected->alignment};
}

void run(Tensor x, Tensor route_W, std::optional<Tensor> route_bias, Tensor gain_bias, Tensor v_W,
         std::vector<Tensor> read, std::vector<Tensor> write, std::vector<Tensor> read_scale,
         std::vector<Tensor> write_scale, std::vector<Tensor> masks, std::vector<I64> slots,
         std::vector<Tensor> read_lo, std::vector<Tensor> write_lo, Tensor gains, Tensor maxima,
         std::vector<Tensor> d_read, std::vector<Tensor> d_write, Tensor d_values,
         std::optional<Tensor> dx, std::optional<Tensor> d_route_W,
         std::optional<Tensor> d_route_bias, std::optional<Tensor> d_gain_bias,
         std::optional<Tensor> d_v_W, std::vector<I64> widths, std::vector<I64> codes,
         std::vector<I64> gain_slots, Tensor scratch, std::vector<I64> descriptor) {
  const auto device = check_arch_table(x, "producer backward x");
  const DeviceGuard guard(device);
  const auto call = select_call(device, widths, codes, gain_slots, descriptor);
  STD_TORCH_CHECK(call.representable, "producer backward geometry exceeds its index range");
  const auto& geometry = call.geometry;
  const auto& routing = call.routing;
  const auto [batch, heads, terms, levels] =
      std::array{call.batch, call.heads, call.terms, call.levels};
  const auto [hidden, channels, tokens, logical, edges] =
      std::array{call.hidden, call.channels, call.tokens, call.logical, call.edges};
  STD_TORCH_CHECK(x.dim() == 3 && x.size(0) == batch && x.size(1) == logical && x.size(2) == hidden,
                  "producer backward x disagrees with the descriptor");
  const auto x_layout = produce::checked_hidden(x, device);
  const I64 route_width = routing.routing, gain_count = routing.gain_count;
  const I64 route_columns = route_width + gain_count;
  operand(route_W, device, Dtype::BFloat16, {heads, route_columns, hidden}, "route_W");
  operand(v_W, device, Dtype::BFloat16, {heads * channels, hidden}, "v_W");
  operand(gain_bias, device, Dtype::Float, {heads, gain_count}, "gain_bias", alignof(float));
  if (route_bias)
    operand(*route_bias, device, Dtype::Float, {heads, route_width}, "route_bias", alignof(float));
  const I64 active = (dx ? PanelLayout::kHidden : 0) | (d_route_W ? PanelLayout::kRouteWeights : 0)
                     | (d_route_bias ? PanelLayout::kRouteBias : 0)
                     | (d_gain_bias ? PanelLayout::kGainBias : 0)
                     | (d_v_W ? WorkspacePlan::kValueWeights : 0);
  STD_TORCH_CHECK(active == edges && (!d_route_bias || route_bias),
                  "producer backward gradient edges disagree with the descriptor");

  std::int8_t maximum_slots[Layout::kMaxGains];
  const auto maximum_count = routing.maximum_slots(maximum_slots);
  operand(gains, device, Dtype::Float, {batch, heads, gain_count, tokens}, "gains", alignof(float));
  operand(maxima, device, Dtype::Float, {batch, heads, maximum_count, tokens}, "maxima",
          alignof(float));
  operand(d_values, device, Dtype::Float, {batch, tokens, heads, channels}, "d_values",
          alignof(float));
  Ranges storage;
  storage.add(x, false, x_layout.span);
  for (const auto* source : {&route_W, &v_W, &gain_bias, &gains, &maxima, &d_values})
    storage.add(*source, false);
  if (route_bias) storage.add(*route_bias, false);

  bw::Plane planes[Layout::kMaxLevels][2]{};
  const auto bind = [&](const auto& hi, const auto& lo, const auto& scales, const auto& gradient,
                        int side) {
    STD_TORCH_CHECK(hi.size() == levels && lo.size() == levels && scales.size() == levels
                        && gradient.size() == levels,
                    "producer backward requires all saved planes and gradients for each level");
    const I64 held = side ? heads * terms : heads;
    for (I64 level = 0; level < levels; ++level) {
      const I64 width = produce::aligned(widths[level]);
      const I64 shape[] = {batch, held, tokens, width};
      operand(hi[level], device, Dtype::Byte, shape, "saved digits", kRoutingAlignment);
      operand(lo[level], device, Dtype::Byte, shape, "saved residual", kRoutingAlignment);
      operand(scales[level], device, Dtype::Float, {batch, held, tokens}, "saved scale",
              alignof(float));
      operand(gradient[level], device, Dtype::Float, shape, "route cotangent");
      for (const auto* tensor : {&hi[level], &lo[level], &scales[level], &gradient[level]})
        storage.add(*tensor, false);
      planes[level][side] = {hi[level].template const_data_ptr<std::uint8_t>(),
                             reinterpret_cast<const std::int8_t*>(lo[level].const_data_ptr()),
                             scales[level].template const_data_ptr<float>(),
                             gradient[level].template const_data_ptr<float>()};
    }
  };
  bind(read, read_lo, read_scale, d_read, 1);
  bind(write, write_lo, write_scale, d_write, 0);
  const std::uint32_t* support[Layout::kMaxRows]{};
  STD_TORCH_CHECK(masks.size() == slots.size(), "producer backward mask slots disagree with masks");
  for (std::size_t i = 0; i < masks.size(); ++i) {
    const auto slot = slots[i];
    STD_TORCH_CHECK(slot >= 0 && slot < (terms + 1) * Layout::kMaxLevels,
                    "producer backward mask slot is outside the call");
    const auto level = slot % Layout::kMaxLevels;
    STD_TORCH_CHECK(level < levels && !support[slot],
                    "producer backward mask slot is duplicate or absent");
    operand(masks[i], device, Dtype::Int,
            {batch, heads, tokens / 32, produce::aligned(widths[level])},
            "producer backward support");
    support[slot] = static_cast<const std::uint32_t*>(masks[i].const_data_ptr());
    storage.add(masks[i], false);
  }

  I64 dx_stride = 0;
  if (dx) {
    STD_TORCH_CHECK(dx->dim() == 3, "producer backward dx needs three dimensions");
    dx_stride = hidden_destination(*dx, call, device, storage);
  }
  const auto bind_output = [&](const auto& tensor, Shape shape, const char* name) {
    if (!tensor) return;
    operand(*tensor, device, Dtype::Float, shape, name, alignof(float));
    storage.add(*tensor, true);
  };
  bind_output(d_route_W, {heads, route_columns, hidden}, "d_route_W");
  bind_output(d_route_bias, {heads, route_width}, "d_route_bias");
  bind_output(d_gain_bias, {heads, gain_count}, "d_gain_bias");
  bind_output(d_v_W, {heads * channels, hidden}, "d_v_W");
  check_operand(scratch, Dtype::Byte, device, "producer backward scratch");
  const I64 alignment =
      !scratch.numel() ? 1 : std::max<I64>(alignof(float), geometry.layout.alignment());
  const auto workspace = WorkspacePlan::recover(geometry, scratch.numel(), alignment);
  STD_TORCH_CHECK(
      scratch.dim() == 1 && workspace
          && reinterpret_cast<std::uintptr_t>(scratch.const_data_ptr()) % alignment == 0,
      "producer backward scratch must be an aligned workspace payload from sizing");
  storage.add(scratch, true);

  bw::Program program;
  unsigned column = 0;
  for (int row = 0; row < routing.rows; ++row) {
    const auto& target = routing.target[row];
    const int level = target.level;
    const auto width = widths[level];
    const auto row_mask =
        support[(target.side ? target.side - 1 : terms) * Layout::kMaxLevels + level];
    STD_TORCH_CHECK(!target.masked || row_mask,
                    "producer backward needs structural support for each sparse solve");
    if (geometry.layout.pitch || d_route_bias || d_gain_bias)
      program.add(target, width, column, planes[level][0], planes[level][1], row_mask,
                  maxima.const_data_ptr<float>(), maximum_count, maximum_slots[target.side],
                  routing.gain_slot, tokens, terms, row + 1 == routing.rows,
                  !d_route_bias && !geometry.layout.pitch);
    column += width;
  }

  const auto stream = current_stream(device);
  auto* work = scratch.mutable_data_ptr<std::uint8_t>();
  const auto* dv = d_values.const_data_ptr<float>();
  auto* dr = output(d_route_W);
  auto* dw = output(d_v_W);
  for (I64 i = 0; i < workspace->schedule.panels; ++i) {
    const auto range = workspace->schedule.range(i);
    const auto launch = projection(call, *workspace, range, x, x_layout.pitch, route_W, v_W, dv, dx,
                                   dx_stride, dr, dw, work);
    if (launch.pack.dst)
      arm_switch<PackSet>({128}, [&](auto arm) {
        FSLA_CUDA_CHECK(bw::launch_pack<decltype(arm)::values[0]>(launch.pack, stream));
      });
    if (geometry.layout.pitch || geometry.layout.bias_columns)
      program.panel(
          geometry.layout, range, workspace->schedule.capacity(), heads, tokens, logical, terms,
          route_width, gain_count, routing.gain_slot, gains.const_data_ptr<float>(), work,
          output(d_route_bias), output(d_gain_bias),
          [&](int width, const bw::Activation& job) {
            arm_switch<ProducePrefillBackwardArmSet>({width}, [&](auto arm) {
              FSLA_CUDA_CHECK(bw::launch_activation<decltype(arm)::values[0]>(job, stream));
            });
          },
          [&](bw::Bias job) {
            if (workspace->bias.bytes && range.count >= bw::Bias::kSlices)
              job.split = reinterpret_cast<float*>(work + workspace->bias.offset);
            arm_switch<BiasSet>({128}, [&](auto arm) {
              FSLA_CUDA_CHECK(bw::launch_bias<decltype(arm)::values[0]>(job, stream));
            });
          });
    const int packed = launch.pack.dst != nullptr;
    if (launch.hidden_blocks) {
      const int words =
          aligned_vector(dv) && aligned_vector(launch.hidden.dx) && dx_stride % 4 == 0 ? 4 : 1;
      arm_switch<HiddenSet>({words, packed}, [&](auto arm) {
        constexpr auto key = decltype(arm)::values;
        FSLA_CUDA_CHECK(
            (bw::launch_hidden<key[0], key[1]>(launch.hidden, launch.hidden_blocks, stream)));
      });
    }
    if (launch.weight_blocks) {
      const int words = aligned_vector(dv) && aligned_vector(dr) && aligned_vector(dw)
                                && aligned_vector(launch.weight.route_partials)
                                && aligned_vector(launch.weight.value_partials)
                            ? 4
                            : 1;
      arm_switch<WeightSet>({words, Layout::kBlockTokens, packed}, [&](auto arm) {
        constexpr auto key = decltype(arm)::values;
        FSLA_CUDA_CHECK((bw::launch_weight<key[0], key[1], key[2]>(launch.weight,
                                                                   launch.weight_blocks, stream)));
      });
    }
  }
}

}  // namespace fsla::produce_prefill_backward
