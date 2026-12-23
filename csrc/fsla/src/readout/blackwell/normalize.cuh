// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One trip of shared loads ahead of the eight channel products (docs/guides/blackwell/readout.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/copy.cuh"
#include "common/atoms/memory.cuh"
#include "common/joint_read.cuh"
#include "readout/blackwell/launch.cuh"
#include "readout/blackwell/storage.cuh"

namespace fsla::readout::blackwell {

struct Trip {
  uint4 first, second;
  float mass;
};

__device__ __forceinline__ Trip load(const Slot& slot, unsigned index, unsigned row, bool high) {
  const auto num = ops::smem_addr(slot.num + index * kPiece);
  const auto first = num + (high ? sizeof(uint4) : 0);
  const auto second = num + (high ? 0 : sizeof(uint4));
  return {ops::load_shared_vec16(first), ops::load_shared_vec16(second),
          ops::load_shared_f32(ops::smem_addr(slot.den + row))};
}

__device__ __forceinline__ uint2 normalize(uint4 sums, float inverse) {
  return {joint_quotients(__uint_as_float(sums.x), __uint_as_float(sums.y), inverse),
          joint_quotients(__uint_as_float(sums.z), __uint_as_float(sums.w), inverse)};
}

__device__ __forceinline__ void store(const Arguments& args, Run run, Piece piece, Trip trip,
                                      bool high) {
  const auto& walk = args.walk;
  const bool live = piece.row < run.rows;
  const unsigned row = run.output + piece.row * walk.heads.size;
  const auto offset = std::uint64_t{live ? row : run.output} * walk.groups.size + piece.group;
  const float inverse = joint_inverse(trip.mass, args.eps);
  const auto a = normalize(trip.first, inverse);
  const auto b = normalize(trip.second, inverse);
  const uint4 result{high ? b.x : a.x, high ? b.y : a.y, high ? a.x : b.x, high ? a.y : b.y};
  ops::store_global_u128_if(args.y + offset * kPiece, result, live);
}

}  // namespace fsla::readout::blackwell
