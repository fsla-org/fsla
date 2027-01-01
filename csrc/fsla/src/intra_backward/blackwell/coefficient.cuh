// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Lane-private routing derivatives and the value score accumulated over read terms.
#pragma once

#include "common/atoms/math.cuh"
#include "common/atoms/tensor.cuh"
#include "intra_backward/blackwell/storage.cuh"

namespace fsla::intra_backward::blackwell {

//: One lane owns sixteen opposing tokens. The Gram fragments become coefficients
//: in place. A single target without dV receives only its surviving Grams.
template <int Depth>
struct Coefficients {
  static_assert(Depth >= 1 && Depth <= 4);
  static constexpr int kHalf = kPanel / 2, kPairs = kHalf / 2, kSurvivors = Depth - 1;
  using Run = ops::TensorRun;
  Run gram[Depth]{};

  template <bool Narrow>
  __device__ static Run decode(Run x) {
    if constexpr (!Narrow) {
#pragma unroll
      for (int j = 0; j < kHalf; ++j)
        x.values[j] = static_cast<float>(__float_as_int(x.values[j])) * 0x1p-12f;
    }
    return x;
  }

  //: The compact ordinal skips the differentiated level. Its own Gram can
  //: vanish even when this derivative is live. At depth one the product is one.
  __host__ __device__ void single(const Run& weight) {
#pragma unroll
    for (int j = 0; j < kHalf; ++j) {
      float x = weight.values[j];
#pragma unroll
      for (int l = 0; l < kSurvivors; ++l) x *= gram[l].values[j];
      gram[0].values[j] = x;
    }
  }

  //: Each pair product serves both derivatives of the other pair and the
  //: value score. Keep the value sum independent of the signed derivative.
  __host__ __device__ void form(const Run& weight, const Run& scale, Run& sum, bool value,
                                bool routing) {
#pragma unroll
    for (int j = 0; j < kHalf; ++j) {
      const float a = gram[0].values[j];
      const float b = Depth >= 2 ? gram[1].values[j] : 1.f;
      const float c = Depth >= 3 ? gram[2].values[j] : 1.f;
      const float d = Depth >= 4 ? gram[3].values[j] : 1.f;
      const float ab = a * b, cd = c * d;
      if (value) sum.values[j] += scale.values[j] * (ab * cd);
      if (routing) {
        const float w = weight.values[j];
        const float left = w * cd;
        gram[0].values[j] = left * b;
        if constexpr (Depth >= 2) gram[1].values[j] = left * a;
        if constexpr (Depth >= 3) {
          const float right = w * ab;
          gram[2].values[j] = right * d;
          if constexpr (Depth >= 4) gram[3].values[j] = right * c;
        }
      }
    }
  }

  __device__ static ops::TensorWords8 pack(const Run& x) {
    ops::TensorWords8 words;
#pragma unroll
    for (int j = 0; j < kPairs; ++j)
      words.values[j] = ops::pack_bf16x2(x.values[2 * j], x.values[2 * j + 1]);
    return words;
  }
};

}  // namespace fsla::intra_backward::blackwell
