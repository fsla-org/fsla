// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One writer's private backward plan (docs/specs/kernels/carry_backward_plan/blackwell.md).
#pragma once

#include <cstddef>
#include <cstdint>

#include "plan/carry_plan.h"

namespace fsla::plan {

struct ScanLayout {
  unsigned reverse, deposit_terms, contraction_terms, tail;
  unsigned destinations, shards, columns, rectangles;
  unsigned primary, secondary, height, leading_lines;
  unsigned image, image_mass, routes, controls;
  unsigned scratch, operand, deposit_bytes, contraction_bytes;
  unsigned selectors, backup, seeds, seed_bytes;
  unsigned input, mass, result, result_stride;
  unsigned tensor_end, shared_end, window_count, logical_tokens;

#if defined(__CUDACC__)
  __host__ __device__
#endif
  constexpr bool
  overlays_mass() const {
    return result + shards * result_stride > mass;
  }
};

struct BackwardPlan {
  CarryPlan geometry;
  ScanLayout scan;
};

//: FIXED by the record ABI. One aligned scan row follows the geometry.
static_assert(sizeof(ScanLayout) == 128 && offsetof(BackwardPlan, scan) == 128);
//: FIXED by the writer stride and allocation alignment.
static_assert(sizeof(BackwardPlan) == 256 && alignof(BackwardPlan) == 128);

#if defined(__CUDACC__)
#define FSLA_SCAN_FN __host__ __device__
#else
#define FSLA_SCAN_FN
#endif

//: Contraction and deposit reuse the upper arena across a worker join.
//: The shared image becomes raw deposit storage after the last contraction.
template <int Share>
FSLA_SCAN_FN constexpr ScanLayout scan_layout(CarryRoute route, unsigned logical, unsigned terms,
                                              bool reverse, unsigned primary, unsigned secondary,
                                              unsigned leading, unsigned height) {
  using Block = CarryBlock;
  using Storage = CarryShapeLayout<Share>;
  constexpr unsigned kRows = Block::kReadRows;
  constexpr unsigned kStreams = Block::kSchedulers;
  constexpr unsigned kStep = Block::kPacket;
  constexpr unsigned kOctet = CarryLayout::kDen;
  const auto maximum = [](unsigned a, unsigned b) { return a > b ? a : b; };
  constexpr unsigned shards = Block::kReadTeams;
  const auto interval = route.fragment * route.banks;
  const auto destinations = (route.volume + interval - 1) / interval;

  ScanLayout out{};
  out.reverse = reverse;
  out.deposit_terms = reverse ? terms : 1;
  out.contraction_terms = reverse ? 1 : terms;
  out.logical_tokens = logical;
  out.window_count = (logical + Block::kWindow - 1) / Block::kWindow;
  out.tail = 1 + (logical - 1) % Block::kWindow;
  out.destinations = destinations;
  out.shards = shards;
  out.primary = primary;
  out.secondary = secondary;
  out.height = height;
  out.leading_lines = leading / kStep;
  out.rectangles = route.read / (kStep * height);

  out.image = Block::kPrefixBytes;
  out.image_mass = out.image + Storage::kVolume * Share * sizeof(std::uint16_t);
  out.routes = out.image_mass + Storage::kVolume * sizeof(float);
  out.controls = Block::kFixedBytes - Block::kControlBytes;
  out.scratch = Block::kFixedBytes;
  out.operand = Block::kOperandBase;
  out.deposit_bytes = 2 * route.panel_bytes;
  out.contraction_bytes = 2 * route.read_pitch;
  out.seed_bytes = kRows * Share * sizeof(std::uint16_t);
  out.seeds = out.operand + shards * out.contraction_bytes;
  out.selectors = out.operand + shards * out.deposit_bytes;
  out.backup = out.seeds + shards * out.seed_bytes;

  constexpr unsigned kColumns = 512, kMetadata = 8;
  out.input = CarryLayout::kStateChannels / kRows + kMetadata;
  out.mass = kColumns - (reverse ? destinations : kStreams) * kOctet;
  out.result = out.input;
  out.columns = reverse ? 2 * kStep : 4 * kStep;
  out.result_stride = out.columns + (reverse ? Share + kOctet : 0);
  out.tensor_end = kColumns;
  constexpr unsigned kSelectorBytes = 2 * 2 * kStep * kOctet * sizeof(std::uint16_t);
  const auto panel_end = out.selectors + (reverse ? shards * kSelectorBytes : 0);
  const auto saved = out.overlays_mass() ? route.volume * 2 * sizeof(float) : 0;
  out.shared_end = maximum(panel_end, unsigned(out.backup + saved));
  return out;
}

#undef FSLA_SCAN_FN

}  // namespace fsla::plan
