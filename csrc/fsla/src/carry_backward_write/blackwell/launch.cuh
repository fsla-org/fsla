// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common/carry/scan_inputs.cuh"

namespace fsla::carry_backward_write::blackwell {
using Inputs = carry::pullback::ReverseInputs;

template <int Depth, int Share, int Window>
cudaError_t capacity(unsigned boxes, unsigned slices, unsigned cluster, int* resident);

template <int Depth, int Share, int Window>
cudaError_t launch(const Inputs& args, unsigned boxes, unsigned slices, cudaStream_t stream);

}  // namespace fsla::carry_backward_write::blackwell
