// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One compacted batch in token-major values and tile-major routing (docs/guides/blackwell/carry.md).
#pragma once

#include "carry/blackwell/list.cuh"
#include "carry/blackwell/queue.cuh"
#include "carry/blackwell/storage.cuh"
#include "common/atoms/copy.cuh"

namespace fsla::carry::blackwell {

template <class Bt, int Depth, int Share, int Window>
struct Gather {
  using S = Storage<Bt, Depth, Share>;
  using V = ValueLayout<Share>;
  const Listing<Depth, Window, false>& list;
  unsigned stream, first, offset;

  //: Consecutive lanes copy adjacent 16-byte value lines. Tail rows and channels fill with zero.
  __device__ void values(unsigned unit, unsigned count, unsigned window) const {
    const auto& args = list.args;
    const unsigned lane = list.lane;
    const unsigned column = V::column(list.box.slice, lane);
    const unsigned row = first + window * Window * args.batch.heads;
    const auto* base = args.values + std::uint64_t{row} * unsigned(args.channels)
                       + (column < args.channels ? column : 0u);
    const auto dst = S::payload((offset + unit) * S::kValueBytes);
    const auto src = S::ids(stream, unit);
    const auto copy = [&](unsigned part) {
      unsigned token[V::kCopies];
      static_for<V::kCopies>([&](auto i) {
        const auto r = part * S::kUnit + lane / V::kLines + i * V::kRows;
        token[i] = ops::load_shared_u32_if(src + 4 * r, r < count);
      });
      static_for<V::kCopies>([&](auto i) {
        const auto r = part * S::kUnit + lane / V::kLines + i * V::kRows;
        const auto* value =
            base + std::uint64_t{token[i] * args.batch.heads} * unsigned(args.channels);
        ops::stage_run_if<16>(dst + part * S::kValueBytes + V::line(lane, i) * 16, value,
                              r < count && column < args.channels);
      });
    };
    copy(0);
    if (ops::lane_any(count > S::kUnit)) copy(1);
  }
};

}  // namespace fsla::carry::blackwell
