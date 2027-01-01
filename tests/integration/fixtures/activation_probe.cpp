// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Test-only launch over the physical planes of one saved producer call.
#include <algorithm>
#include <array>
#include <stdexcept>
#include <exception>
#include <string>

#include "activation_probe_selection.inc"
#include "bias_probe_selection.inc"
#include "hidden_probe_selection.inc"
#include "weight_probe_selection.inc"
#include "common/tensor_map.cuh"
#include "common/arm_switch.cuh"
#include "produce_prefill_backward/blackwell/schedule.cuh"

namespace fsla::produce_prefill_backward::blackwell {
template <int Width>
cudaError_t launch_activation(const Activation& args, cudaStream_t stream);

template <int Words, int Width, int Packed>
cudaError_t launch_weight(const Weight& args, unsigned blocks, cudaStream_t stream);

template <int Words, int Packed>
cudaError_t launch_hidden(const Hidden& args, unsigned blocks, cudaStream_t stream);

template <int Threads>
cudaError_t launch_bias(const Bias& args, cudaStream_t stream);

}  // namespace fsla::produce_prefill_backward::blackwell

namespace {
using namespace fsla::produce_prefill_backward;
namespace bw = fsla::produce_prefill_backward::blackwell;

FSLA_DEFINE_ARM_SET(ActivationSet, ACTIVATION_PROBE);
FSLA_DEFINE_ARM_SET(BiasSet, BIAS_PROBE);
FSLA_DEFINE_ARM_SET(HiddenSet, HIDDEN_PROBE);
FSLA_DEFINE_ARM_SET(WeightSet, WEIGHT_PROBE);

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}  // namespace

extern "C" const char* pullback(const int* shape, const int* widths, const int* codes,
                                const std::int8_t* slots, const bw::Plane* planes,
                                const std::uint32_t* const* masks, const float* gains,
                                const float* maxima, std::uint8_t* scratch, std::int64_t payload,
                                float* db, float* dg, std::uint16_t* trace, float* bias_split, cudaStream_t stream) {
  static thread_local std::string error;
  try {
    const auto [batch, heads, tokens, logical, levels, terms, routed, gain_count, max_count, edges, bias_only, panel] =
        std::array<int, 12>{shape[0], shape[1], shape[2], shape[3], shape[4],
                            shape[5], shape[6], shape[7], shape[8], shape[9], shape[10], shape[11]};
    const auto layout = PanelLayout::of(batch, tokens, heads, routed, gain_count, edges);
    const auto plan = layout.recover(payload);
    if (layout.bias_columns > UINT32_MAX) return "bias panel stride too large";
    if (!plan || !payload || !scratch || reinterpret_cast<std::uintptr_t>(scratch) % layout.alignment())
      return "invalid panel";
    bw::Program program{};
    int column = 0, saved = 0;
    for (int side = 0; side <= terms; ++side) {
      for (int level = 0; level < levels; ++level) {
        const int code = codes[side * levels + level];
        if (code < 0) continue;
        fsla::produce::RowTarget row{0, static_cast<std::uint8_t>(level), static_cast<std::uint8_t>(side),
                                     static_cast<std::uint8_t>(code), code != 0};
        bool plain = slots[side] < 0;
        if (!side) {
          for (int r = 1; r <= terms; ++r) {
            if (codes[r * levels + level] >= 0) continue;
            row.tied |= 1u << (r - 1);
            plain |= slots[r] < 0;
          }
        }
        const auto offset = level == 0 && !plain ? saved++ : -1;
        const auto* mask = masks[(side ? side - 1 : terms) * levels + level];
        program.add(row, widths[level], column, planes[2 * level], planes[2 * level + 1],
                    mask, maxima, max_count, offset, slots, tokens, terms,
                    column + widths[level] == routed, !db && !layout.pitch);
        column += widths[level];
      }
    }
    if (column != routed || saved != max_count) return "projection span or maximum count";
    if (panel < -1 || panel >= plan->panels) return "invalid panel index";
    for (std::int64_t i = panel < 0 ? 0 : panel; i < (panel < 0 ? plan->panels : panel + 1); ++i) {
      const auto span = plan->range(i);
      program.panel(layout, span, plan->capacity(), heads, tokens, logical, terms, routed,
                    gain_count, slots, gains, scratch, db, dg,
                    [&](int width, const bw::Activation& args) {
                      if (bias_only) return;
                      fsla::arm_switch<ActivationSet>({width}, [&](auto arm) {
                        check(bw::launch_activation<decltype(arm)::values[0]>(args, stream));
                      });
                    },
                    [&](bw::Bias args) {
                      args.split = bias_split;
                      fsla::arm_switch<BiasSet>({128}, [&](auto arm) {
                        check(bw::launch_bias<decltype(arm)::values[0]>(args, stream));
                      });
                    });
      if (trace && layout.pitch)
        check(cudaMemcpyAsync(trace + span.first * PanelLayout::kRows * layout.pitch, scratch,
                              layout.z_bytes(span.count), cudaMemcpyDeviceToDevice, stream));
    }
    return nullptr;
  } catch (const std::exception& e) {
    error = e.what();
    return error.c_str();
  }
}

//: Private projection over one packed panel. The Z origin is panel-local, while
//: the value and output origins remain at the segment's first batch.
extern "C" const char* hidden_pullback(const int* shape, std::int64_t stride, void* z,
                                       void* wr, void* wv, const float* dv, float* dx,
                                       const void* packed, cudaStream_t stream) {
  static thread_local std::string error;
  try {
    using Layout = fsla::plan::ProduceLayout;
    const auto [tokens, logical, routed, values, hidden, pitch, first, rows, batch] =
        std::array<int, 9>{shape[0], shape[1], shape[2], shape[3], shape[4],
                           shape[5], shape[6], shape[7], shape[8]};
    if (logical < 1 || batch < 1 || tokens != Layout::tiled_tokens(logical)
        || !Layout::valid_hidden(hidden) || std::int64_t{batch} * tokens > INT32_MAX
        || std::int64_t{first} + rows > std::int64_t{batch} * tokens
        || routed < 1 || values < 2 || values % 2 || first < 0 || rows <= 0
        || rows % Layout::kRowTokens || first % Layout::kRowTokens
        || routed > INT32_MAX - (Layout::kStepK - 1)
        || pitch != Layout::rounded(routed, Layout::kStepK)
        || (batch > 1 && stride < std::int64_t{logical} * hidden))
      return "invalid hidden geometry";
    bw::Hidden args{};
    const auto map = [](CUtensorMap& out, void* ptr, int width, int extent, int height) {
      fsla::encode_map_3d(&out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, sizeof(std::uint16_t),
                          ptr, width, extent, 1, Layout::kStageK, height,
                          CU_TENSOR_MAP_SWIZZLE_128B);
    };
    map(args.z, z, pitch, rows, Layout::kBlockTokens);
    map(args.route, wr, hidden, routed, Layout::kStageK);
    map(args.value, wv, hidden, values, Layout::kStageK);
    if (packed) {
      const auto pack_pitch = Layout::rounded(values, Layout::kStepK);
      fsla::encode_map_3d(&args.packed_values, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
                          const_cast<void*>(packed), pack_pitch, rows, 1,
                          Layout::kStageK, Layout::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    args.dv = dv;
    args.dx = dx;
    args.batch_stride = stride;
    args.first = first;
    args.rows = rows;
    args.logical = logical;
    args.hidden = hidden;
    args.values = values;
    args.route_stages = Layout::stages(routed);
    args.value_stages = Layout::stages(values);
    args.columns = fsla::RowDivisor::of(1 + (hidden - 1) / Layout::kBlockTokens);
    args.sequence = fsla::RowDivisor::of(tokens);
    const auto blocks = std::int64_t{args.columns.size} * (1 + (rows - 1) / Layout::kBlockTokens);
    if (blocks > INT32_MAX) return "hidden grid too large";
    const bool vector = values % 4 == 0 && stride % 4 == 0 &&
        (reinterpret_cast<std::uintptr_t>(dv) | reinterpret_cast<std::uintptr_t>(dx)) % 16 == 0;
    fsla::arm_switch<HiddenSet>({vector ? 4 : 1, packed ? 1 : 0}, [&](auto arm) {
      check(bw::launch_hidden<decltype(arm)::values[0], decltype(arm)::values[1]>(args, static_cast<unsigned>(blocks), stream));
    });
    return nullptr;
  } catch (const std::exception& e) {
    error = e.what();
    return error.c_str();
  }
}

//: The two parameter families share a grid but never a destination row.
extern "C" const char* weight_pullback(const int* shape, std::int64_t stride, void* z,
                                       void* x, const float* dv, float* dr, float* dw, float* partials,
                                       std::int64_t allowance, unsigned wanted, unsigned wanted_route,
                                       const void* packed, cudaStream_t stream) {
  static thread_local std::string error;
  try {
    using Layout = fsla::plan::ProduceLayout;
    const auto [batch, logical, hidden, routed, values, pitch, first, tiles, width] =
        std::array<int, 9>{shape[0], shape[1], shape[2], shape[3], shape[4],
                           shape[5], shape[6], shape[7], shape[8]};
    const auto tokens = Layout::tiled_tokens(logical);
    if (logical < 1 || batch < 1 || tokens * batch > INT32_MAX || !Layout::valid_hidden(hidden)
        || first < 0 || tiles < 1 || std::int64_t{first} + tiles > batch * tokens / Layout::kRowTokens
        || values < 2 || values % 2 || routed < 1 || routed > INT32_MAX - Layout::kStepK
        || pitch != Layout::rounded(routed, Layout::kStepK)
        || stride < std::int64_t{logical} * hidden || stride % Layout::kColumnGranule
        || stride > Layout::kMaxMapStride / 2 || (!dr && !dw) || width <= 0 || !wanted || wanted > bw::Weight::kMaxSlices
        || !wanted_route || wanted_route > bw::Weight::kMaxSlices || allowance < 0 || (allowance && !partials))
      return "invalid weight geometry";
    bw::Weight args{};
    if (dr)
      fsla::encode_map_3d(&args.z, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, z, pitch,
                          tiles * Layout::kRowTokens, 1, Layout::kStageK, Layout::kStageK,
                          CU_TENSOR_MAP_SWIZZLE_128B);
    fsla::encode_map_3d(&args.x, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x, hidden, logical,
                        batch, Layout::kStageK, Layout::kStageK, CU_TENSOR_MAP_SWIZZLE_128B,
                        1, 2 * stride);
    args.first_tile = first;
    args.tiles = tiles;
    args.hidden = hidden;
    args.routed = routed;
    args.values = values;
    args.route = dr;
    args.value = dw;
    if (packed && dw) {
      const auto pack_pitch = Layout::rounded(values, Layout::kStepK);
      fsla::encode_map_3d(&args.packed_values, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
                          const_cast<void*>(packed), pack_pitch, tiles * Layout::kRowTokens, 1,
                          Layout::kStageK, Layout::kStageK, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    args.dv = dv;
    args.sequence_tiles = fsla::RowDivisor::of(tokens / Layout::kRowTokens);
    args.columns = fsla::RowDivisor::of(1 + (hidden - 1) / width);
    args.route_tiles = dr ? 1 + (routed - 1) / Layout::kBlockTokens : 0;
    const unsigned value_tiles = dw ? 1 + (values - 1) / Layout::kBlockTokens : 0;
    const auto split = [&](unsigned request, const float* dst, std::int64_t words,
                           std::int64_t bytes) {
      return dst ? std::min<std::uint64_t>({request, static_cast<unsigned>(tiles),
                                           bytes / sizeof(float) / words + 1}) : 1;
    };
    const std::int64_t route_words = std::int64_t{routed} * hidden;
    const std::int64_t value_words = std::int64_t{values} * hidden;
    args.route_slices = split(wanted_route, dr, route_words, allowance);
    const auto route_extra = (args.route_slices - 1) * route_words;
    args.slices = split(wanted, dw, value_words, allowance - route_extra * sizeof(float));
    args.route_slice_tiles = tiles / args.route_slices;
    args.route_extra_tiles = tiles % args.route_slices;
    args.slice_tiles = tiles / args.slices;
    args.extra_tiles = tiles % args.slices;
    args.route_partials = partials;
    args.value_partials = partials ? partials + route_extra : nullptr;
    args.routing_tiles = fsla::RowDivisor::of(args.route_tiles ? args.route_tiles : 1);
    args.value_tiles = fsla::RowDivisor::of(value_tiles ? value_tiles : 1);
    const auto blocks = std::int64_t{args.columns.size} *
        (std::int64_t{args.route_tiles} * args.route_slices + std::int64_t{value_tiles} * args.slices);
    if (blocks > INT32_MAX) return "weight grid too large";
    const bool vector = (!dw || values % 4 == 0) &&
        (reinterpret_cast<std::uintptr_t>(dv) | reinterpret_cast<std::uintptr_t>(dr)
         | reinterpret_cast<std::uintptr_t>(dw)) % 16 == 0;
    fsla::arm_switch<WeightSet>({vector ? 4 : 1, width, packed ? 1 : 0}, [&](auto arm) {
      check(bw::launch_weight<decltype(arm)::values[0], decltype(arm)::values[1], decltype(arm)::values[2]>(
          args, static_cast<unsigned>(blocks), stream));
    });
    return nullptr;
  } catch (const std::exception& e) {
    error = e.what();
    return error.c_str();
  }
}
