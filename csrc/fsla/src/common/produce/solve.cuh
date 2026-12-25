// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>
#include "common/atoms/math.cuh"

namespace fsla::produce {

//: FIXED by the sweeps each activation's threshold takes (docs/specs/kernels/producer/blackwell.md#the-nest).
inline constexpr int kSweepCap = 16;
inline constexpr float kLog2e = 1.4426950408889634f, kLn2 = 0.6931471805599453f;
inline constexpr float kSeriesBelow = 9.765625e-4f;

__device__ __forceinline__ float softplus(float x) {
  const float t = ops::exp2_approx(-fabsf(x) * kLog2e);
  const float series = t * fmaf(-0.5f, t, 1.0f);
  const float tail = t < kSeriesBelow ? series : kLn2 * ops::log2_approx(1.0f + t);
  return fmaxf(x, 0.0f) + tail;
}

inline constexpr float kRound = 8388608.0f;
inline constexpr float kDigits = 255.0f;
//: FIXED by a byte select's encoding: the low byte of each of two words.
inline constexpr unsigned kByteOfEach = 0x40u;

__device__ __forceinline__ float rounded_digit(float value, float digits) {
  return fmaf(value, digits, kRound);
}

}  // namespace fsla::produce
