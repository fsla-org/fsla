// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/row_divisor.cuh"
#include "produce_prefill_backward/panel.h"

namespace fsla::produce_prefill_backward::blackwell {

//: One write with every tied use, or one independent read. The maximum pointer
//: starts at the first supplying plane, including the ungained tied-read case.
struct Solve {
  const std::uint8_t* hi;
  const std::int8_t* lo;
  const std::uint32_t* support;
  const float* maximum;
  const float* d_read;
  const float* first_gradient;
  unsigned first_side, first_stride;
  int first_slot;
  unsigned maximum_stride, column, width, uses;
  unsigned owner, code;
  bool first_level, clears_tail;
};

struct Activation {
  Solve solves[plan::ProduceLayout::kMaxRows];
  std::int8_t slots[plan::ProduceLayout::kMaxGains];
  const float* gains;
  std::uint16_t* z;
  float* partials;
  RowDivisor jobs, sequence_tiles;
  unsigned first_tile, count, tokens, logical, heads, terms;
  unsigned routed, gain_count, route_bias, gain_bias;
  std::int64_t pitch;
};

struct Hidden {
  CUtensorMap z, route, value, packed_values;
  const float* dv;
  float* dx;
  std::int64_t batch_stride;
  RowDivisor columns, sequence;
  unsigned first, rows, logical, hidden, values, route_stages, value_stages;
};

struct Weight {
  //: FIXED by the maximum number of independent partial loads in the finish.
  static constexpr unsigned kMaxSlices = 8;
  CUtensorMap z, x, packed_values;
  const float* dv;
  float *route, *value, *route_partials, *value_partials;
  RowDivisor columns, sequence_tiles, value_tiles, routing_tiles;
  unsigned slices, slice_tiles, extra_tiles, route_slices, route_slice_tiles, route_extra_tiles;
  unsigned first_tile, tiles, route_tiles, routed, hidden, values;
};

struct Bias {
  //: FIXED by the independent partial loads in the finish.
  static constexpr unsigned kSlices = 4;
  const float* partials;
  float* route;
  float* gain;
  RowDivisor columns;
  unsigned route_width, tiles;
  std::int64_t total;
  float* split = nullptr;
};

}  // namespace fsla::produce_prefill_backward::blackwell
