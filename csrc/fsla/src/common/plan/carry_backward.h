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

//: The contraction placement is fixed before it acquires any slot. Only the
//: disjoint two-team execution needs both phases' input ports simultaneously.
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
  const auto minimum = [](unsigned a, unsigned b) { return a < b ? a : b; };
  const auto maximum = [](unsigned a, unsigned b) { return a > b ? a : b; };
  const auto w = route.workers;
  const auto both = route.concurrent();
  const auto shards = minimum(w, Storage::kPartialSlots);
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
  out.controls = out.routes + Storage::kVolume * 3 * sizeof(std::uint32_t);
  out.scratch = out.controls + Block::kControlBytes;
  out.operand = out.scratch + kStreams * Block::kScratchBytes;
  out.deposit_bytes = 2 * route.panel_bytes + route.fold_pitch;
  out.contraction_bytes = route.read_pitch;
  out.seed_bytes = kRows * Share * sizeof(std::uint16_t);
  const auto deposits = w * out.deposit_bytes;
  const auto seed_offset = (both ? deposits : 0) + w * out.contraction_bytes;
  out.seeds = out.operand + seed_offset;
  out.selectors = out.operand + maximum(deposits, seed_offset + shards * out.seed_bytes);
  //: Two stages, two selector substeps, 16 rows by eight BF16 columns each.
  constexpr unsigned kSelectorBytes = 2 * 2 * kStep * kOctet * sizeof(std::uint16_t);
  out.backup = out.selectors + (reverse ? w * kSelectorBytes : 0);
  out.shared_end = out.backup + (reverse && !both ? route.volume * 2 * sizeof(float) : 0);

  constexpr unsigned kColumns = 512;
  constexpr unsigned kMetadata = 8;
  out.input = CarryLayout::kStateChannels / kRows + kMetadata;
  const auto ports_end = out.input + w * kStep;
  out.mass = reverse ? ports_end : kColumns - kStreams * kOctet;
  const auto deposit_end = ports_end + (reverse ? destinations * kOctet : 0);
  out.result = both ? deposit_end : out.input;
  const auto wide = out.result + shards * (Share + kOctet + 2 * kStep) <= kColumns;
  out.columns = reverse ? (wide ? 2 : 1) * kStep : (both ? 4 : 2) * kStep;
  out.result_stride = out.columns + (reverse ? Share + kOctet : 0);
  out.tensor_end =
      reverse ? maximum(deposit_end, out.result + shards * out.result_stride) : kColumns;
  return out;
}

#undef FSLA_SCAN_FN

}  // namespace fsla::plan
