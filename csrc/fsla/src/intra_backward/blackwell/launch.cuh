// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "intra_backward/blackwell/walk.cuh"

namespace fsla::intra_backward::blackwell {

inline void bind_layout(Arguments& args, const layout::Shape& shape, const layout::Grid& grid) {
  args.grid = grid;
  args.divisors = Divisors::of(grid);
  args.channels = shape.channels;
  args.terms = shape.terms;
  args.digits = shape.digits(0, shape.levels);
  for (int i = 0; i < grid.families; ++i) {
    const auto& stripe = grid.stripes[i];
    auto& f = args.family[i];
    f.input_step = stripe.query ? stripe.slices / stripe.terms : 0;
    f.output_step = stripe.query ? stripe.outputs / stripe.terms : 0;
    for (int j = 0; j < shape.levels; ++j) f.levels[j] = level(shape, stripe, j);
    if (grid.full.windows) f.full = shape.placement(stripe, grid.full.runs[i].owners);
    if (grid.tail.windows) f.tail = shape.placement(stripe, grid.tail.runs[i].owners);
  }
}

template <int Depth, int Widest, int Channels>
cudaError_t launch(const Arguments& args, cudaStream_t stream);

}  // namespace fsla::intra_backward::blackwell
