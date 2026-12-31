// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Test-only launch over the physical planes of one saved producer call.
#include <array>
#include <stdexcept>
#include <exception>
#include <string>

#include "activation_probe_selection.inc"
#include "bias_probe_selection.inc"
#include "common/arm_switch.cuh"
#include "produce_prefill_backward/blackwell/schedule.cuh"

namespace fsla::produce_prefill_backward::blackwell {
template <int Width>
cudaError_t launch_activation(const Activation& args, cudaStream_t stream);

template <int Threads>
cudaError_t launch_bias(const Bias& args, cudaStream_t stream);

}  // namespace fsla::produce_prefill_backward::blackwell

namespace {
using namespace fsla::produce_prefill_backward;
namespace bw = fsla::produce_prefill_backward::blackwell;

FSLA_DEFINE_ARM_SET(ActivationSet, ACTIVATION_PROBE);
FSLA_DEFINE_ARM_SET(BiasSet, BIAS_PROBE);

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}  // namespace

extern "C" const char* pullback(const int* shape, const int* widths, const int* codes,
                                const std::int8_t* slots, const bw::Plane* planes,
                                const std::uint32_t* const* masks, const float* gains,
                                const float* maxima, std::uint8_t* scratch, std::int64_t payload,
                                float* db, float* dg, std::uint16_t* trace, cudaStream_t stream) {
  static thread_local std::string error;
  try {
    const auto [batch, heads, tokens, logical, levels, terms, routed, gain_count, max_count, edges] =
        std::array<int, 10>{shape[0], shape[1], shape[2], shape[3], shape[4],
                            shape[5], shape[6], shape[7], shape[8], shape[9]};
    const auto layout = PanelLayout::of(batch, tokens, heads, routed, gain_count, edges);
    const auto plan = layout.recover(payload);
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
    for (std::int64_t i = 0; i < plan->panels; ++i) {
      const auto span = plan->range(i);
      program.panel(layout, span, plan->capacity(), heads, tokens, logical, terms, routed,
                    gain_count, slots, gains, scratch, db, dg,
                    [&](int width, const bw::Activation& args) {
                      fsla::arm_switch<ActivationSet>({width}, [&](auto arm) {
                        check(bw::launch_activation<decltype(arm)::values[0]>(args, stream));
                      });
                    },
                    [&](const bw::Bias& args) {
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
