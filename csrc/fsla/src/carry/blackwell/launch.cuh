// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

namespace fsla::carry::blackwell {
struct ScheduleInputs;
template <int Depth, int Share, int Window, int Stamp>
cudaError_t capacity(unsigned boxes, unsigned slices, unsigned cluster, int* resident);

template <int Depth, int Share, int Window, int Stamp>
cudaError_t launch(const ScheduleInputs& args, unsigned boxes, unsigned slices, bool dependent,
                   cudaStream_t stream);
}  // namespace fsla::carry::blackwell
