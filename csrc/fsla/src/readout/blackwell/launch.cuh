// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "readout/blackwell/walk.cuh"

namespace fsla::readout::blackwell {

struct Arguments {
  const float* num;
  const float* den;
  __nv_bfloat16* y;
  float eps;
  Walk walk;
};

template <int Stamp>
cudaError_t launch(const float* num, const float* den, __nv_bfloat16* y, float eps, unsigned batch,
                   unsigned tokens, unsigned heads, unsigned channels, unsigned sms,
                   Destination destination, cudaStream_t stream);

}  // namespace fsla::readout::blackwell
