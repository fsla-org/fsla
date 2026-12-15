// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One compacted batch in token-major values and tile-major routing (docs/guides/blackwell/carry.md).
#pragma once

#include "carry/blackwell/list.cuh"
#include "carry/blackwell/storage.cuh"
#include "common/atoms/copy.cuh"

namespace fsla::carry::blackwell {

template <class Bt, int Depth, int Share, int Window, bool Read>
struct Gather {
  using S = Storage<Bt, Depth, Share>;
  const Listing<Depth, Window, Read>& list;
  Stream planes;
  unsigned first_row;
  unsigned first_tile;
  int lines, capacity;

  //: @region values
  __device__ void values(int unit, int row, int count, ops::SmemAddr completion) const {
    const int lane = list.lane;
    const int start = (lane & 7) * 4;
    const int4 rows{ops::lane_broadcast(row, start), ops::lane_broadcast(row, start + 1),
                    ops::lane_broadcast(row, start + 2), ops::lane_broadcast(row, start + 3)};
    int at = unit + lane / 4;
    if (at >= capacity) at -= capacity;
    const auto dst = S::payload(planes.values + at * S::kValueBytes + (lane % 4) * 4 * Share * 2);
    ops::gather_rows(dst, &list.args.value_map, list.box.slice * Share, rows, completion,
                     lane < 8 && lane / 4 * S::kUnit < count);
  }

  //: @region routing
  __device__ void stage(int window, Digits digits, int unit, unsigned entry, int count,
                        ops::SmemAddr ready) const {
    const auto& args = list.args;
    const int lane = list.lane;
    const bool live = lane < count;
    const bool reserved = lane / S::kUnit * S::kUnit < count;
    const unsigned token = window * Window + (Read ? entry % Window : entry);
    const unsigned tiles = static_cast<unsigned>(args.tokens) / 64;
    const unsigned offset = (Read ? (entry / Window) * tiles : 0) + (token >> 6);
    const unsigned tile = first_tile + offset;
    int at = unit + lane / S::kUnit;
    if (at >= capacity) at -= capacity;
    const int within = lane % S::kUnit;
    auto dst = S::payload(planes.routes + (at * lines * S::kUnit + within) * S::kLineBytes);
    const unsigned index = list.box.head * args.tokens + token;
    constexpr int kScales = Depth <= 2 ? Depth : 4;
    const auto scale = S::payload(planes.scales + (at * kScales * S::kUnit + within) * 4);
    const auto& source = Read ? args.read[0] : args.write;

    if constexpr (!Read)
      static_for<Depth>([&](auto i) {
        ops::stage_reserved<4>(scale + i * S::kUnit * 4, args.scales[i] + index, reserved, live);
      });
    static_for<Depth>([&](auto i) {
      const auto block = digit(digits, i) >> 4;
      const auto pitch = args.tile_bytes[i];
      const auto* base = source.digits[i] + block * 1024 + (token & 63) * 16;
      const int runs = max(1, (1 << digit(list.extent_bits, i)) / S::kUnit);
      const auto* src = base + std::uint64_t{tile} * pitch;
      ops::stage_reserved<16>(dst, src, reserved, live);
      dst += S::kUnit * S::kLineBytes;
#pragma unroll 1
      for (int run = 1; ops::lane_any(run < runs); ++run) {
        src += 1024;
        ops::stage_reserved<16>(dst, src, reserved, live);
        dst += S::kUnit * S::kLineBytes;
      }
    });
    if constexpr (!Read) {
      const int row = live ? static_cast<int>(first_row + token * args.batch.heads) : -1;
      values(unit, row, count, ready);
    }
  }
};

}  // namespace fsla::carry::blackwell
