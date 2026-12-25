// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A decode warp's stamps at the arm's stamp level: warpline's cursor at coarse, nothing at none
// (docs/specs/measurement/stamps.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/stamp_rows.cuh"
#include "produce_decode/blackwell/decode_stamps.h"

namespace fsla::produce_decode::blackwell {

//: The unstamped arm's: every call is nothing, so the arm reads no clock.
template <int Stamp>
struct DecodeCursor {
  __device__ __forceinline__ void open(uint3, dim3, dim3, uint3) {}

  __device__ __forceinline__ void stamp(std::uint32_t, std::uint32_t, bool = true) {}

  __device__ __forceinline__ void waited(bool = true) {}

  __device__ __forceinline__ void close() {}
};

//: The coarse arm's: the launch's two edges marked on both clocks, and a stamp where `on`, a value the warp shares.
template <>
struct DecodeCursor<1> {
  warpline::Cursor<DecodeStamps::kCap> at;

  __device__ __forceinline__ void open(uint3 block, dim3 grid, dim3 threads, uint3 thread) {
    at = stamp_rows::warp_cursor<DecodeStamps::kCap>(block, grid, threads, thread);
    at.mark(warpline::id(warpline::kLaunchBegin, 0));
  }

  __device__ __forceinline__ void stamp(std::uint32_t kind, std::uint32_t site, bool on = true) {
    if (on) at.stamp(warpline::id(kind, site));
  }

  //: After a named barrier's wait and before the stamp that ends it: a clock read does not wait for the barrier.
  __device__ __forceinline__ void waited(bool on = true) {
    if (on) warpline::after_wait();
  }

  __device__ __forceinline__ void close() {
    at.mark(warpline::id(warpline::kLaunchEnd, 0));
    at.close();
  }
};

}  // namespace fsla::produce_decode::blackwell
