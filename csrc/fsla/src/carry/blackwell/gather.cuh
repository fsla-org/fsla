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
  using V = ValueLayout<Share>;
  const Listing<Depth, Window, Read>& list;
  Stream planes;
  unsigned first_row;
  unsigned first_tile;
  int lines, capacity;

  //: @region values
  __device__ void values(unsigned unit, unsigned units) const {
    const auto& args = list.args;
    const unsigned lane = list.lane;
    const unsigned column = V::column(list.box.slice, lane);
    const unsigned limit = V::limit(column, args.channels);
    const auto ids = S::payload(planes.tokens + V::first(lane) * 4);
    const auto base = reinterpret_cast<std::uintptr_t>(args.values) + column * 2;
    const unsigned pitch = args.channels * 2u;
    const auto dst = S::payload(planes.values);
#pragma unroll 1
    do {
      const auto index = ids + unit * S::kUnit * 4;
      const auto at = dst + unit * S::kValueBytes;
      const auto rows = [&] {
        if constexpr (V::kCopies == 4)
          return ops::load_shared_v4(index);
        else {
          const auto pair = ops::load_shared_u64(index);
          return uint4{pair.x, pair.y, 0, 0};
        }
      }();
      const unsigned row[]{rows.x, rows.y, rows.z, rows.w};
      static_for<V::kCopies>([&](auto i) {
        const auto swizzled = V::line(lane, i);
        const auto src = base + std::uint64_t{row[i]} * pitch;
        const bool live = row[i] < limit;
        ops::stage_run_if<16>(at + swizzled * 16, reinterpret_cast<const void*>(src), live);
      });
      if (++unit == capacity) unit = 0;
    } while (ops::lane_any(--units != 0));
  }

  //: @region routing
  __device__ void stage(int window, Digits digits, int unit, unsigned entry, int count) const {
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
      const unsigned row = live ? first_row + token * args.batch.heads : ~0u;
      const auto pos = V::index(within);
      const auto address = S::payload(planes.tokens + (at * S::kUnit + pos) * 4);
      ops::store_shared_u32_if(address, row, reserved);
    }
  }
};

}  // namespace fsla::carry::blackwell
