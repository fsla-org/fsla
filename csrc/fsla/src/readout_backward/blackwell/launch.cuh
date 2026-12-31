// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/row_divisor.cuh"

namespace fsla::readout_backward::blackwell {

struct Arguments {
  const float4* num;
  const float* den;
  const uint2* dy;
  float4* dn;
  float* dd;
  float* reciprocal;
  RowDivisor heads;
  unsigned planes, tokens, logical, groups;
  float eps;
};

template <int Lanes>
cudaError_t launch(const Arguments& args, cudaStream_t stream);

}  // namespace fsla::readout_backward::blackwell
