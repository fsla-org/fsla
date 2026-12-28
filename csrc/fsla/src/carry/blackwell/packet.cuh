// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Local prefix positions and natural-order packet storage.
#pragma once

#include "carry/blackwell/program.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/warp.cuh"

namespace fsla::carry::blackwell {

struct alignas(128) IdStage {
  //: FIXED by two 32-packet payloads and the 128-byte alignment skew.
  static constexpr unsigned kPositions = 2 * InstructionBatch::kPackets * InstructionBatch::kPacket;
  static constexpr unsigned kBytes = plan::CarryBlock::kStagingBytes;
  std::uint16_t ids[kBytes / sizeof(std::uint16_t)];

  __host__ __device__ static constexpr unsigned capacity(unsigned width) {
    return kPositions >> (width >> 1);
  }

  __host__ __device__ static constexpr unsigned base(unsigned list, unsigned width) {
    return list * capacity(width) + 8 * (list + (list & 2));
  }

  __device__ void clear(unsigned lane) {
    //: Every packet read, including its padding, must be initialized before scatter.
    const auto first = ops::smem_addr(ids) + lane * sizeof(uint4);
    const uint4 empty{~0u, ~0u, ~0u, ~0u};
    static_for<4>([&](auto i) {
      ops::store_shared_u128_if(first + i * InstructionBatch::kActions * sizeof(uint4), empty,
                                true);
    });
    ops::store_shared_u128_if(first + kPositions * sizeof(std::uint16_t), empty, lane < 8);
    ops::warp_sync();
  }
};

__host__ __device__ constexpr unsigned member(uint4 v, unsigned i) {
  return i < 2 ? (i ? v.y : v.x) : (i == 2 ? v.z : v.w);
}

//: One warp owns the whole list. Lane l holds four words starting at token 128l.
struct WordRun {
  unsigned bits[4], begin[4];

  //: Trim only the two boundary words. Every other word is either absent or unchanged.
  __host__ __device__ WordRun slice(unsigned first, unsigned end) const {
    WordRun out{};
    unsigned rest[4];
    static_for<4>([&](auto j) {
      const unsigned at = begin[j];
      const bool whole = at >= first && at + 32 <= end;
      out.bits[j] = whole ? bits[j] : 0;
      rest[j] = !whole && at < end && at + 32 > first ? bits[j] : 0;
      out.begin[j] = at > first ? at - first : 0;
    });
    //: Only words touching a slice boundary need individual bit positions.
#pragma unroll 1
    for (unsigned n = 0;; ++n) {
      const unsigned more = rest[0] | rest[1] | rest[2] | rest[3];
#ifdef __CUDA_ARCH__
      if (!ops::lane_any(more != 0)) break;
#else
      if (!more) break;
#endif
      static_for<4>([&](auto j) {
        const unsigned index = begin[j] + n;
        const unsigned take = rest[j] & -rest[j];
        out.bits[j] |= (index >= first && index < end) ? take : 0;
        rest[j] ^= take;
      });
    }
    return out;
  }

  __device__ void scatter(IdStage& stage, unsigned list, unsigned width, unsigned lane) const {
    const auto base = ops::smem_addr(stage.ids + IdStage::base(list, width));
    unsigned live[4];
    static_for<4>([&](auto j) { live[j] = bits[j]; });
    unsigned address[4];
    static_for<4>([&](auto j) { address[j] = ops::taken_here(2 * begin[j]); });
    const unsigned start = ops::taken_here(128 * lane);
    unsigned cursor = base;
    bool more;
    do {
      unsigned minus[4], index[4];
      unsigned active[4];
      static_for<4>([&](auto j) {
        const auto dec = ops::decrement_with_carry(live[j]);
        minus[j] = dec.x;
        active[j] = dec.y;
      });
      static_for<4>(
          [&](auto j) { index[j] = ops::bit_count(ops::taken_here(minus[j] & ~live[j])); });

      static_for<4>([&](auto j) {
        ops::store_shared_u16_if(address[j] + cursor, start + (32 * j + index[j]), active[j] != 0);
        live[j] = ops::taken_here(live[j] & minus[j]);
      });
      more = ops::lane_any((live[0] | live[1] | live[2] | live[3]) != 0);
      cursor += 2;
    } while (more);
  }
};

struct MaskBatch {
  uint4 row[4];

  //: Independent halves cannot carry into one another, even for two complete lists.
  __device__ uint4 index(WordRun (&runs)[4]) const {
    uint4 totals{};
    int scan[2]{};
    static_for<4>([&](auto b) {
      unsigned n = 0;
      static_for<4>([&](auto j) {
        const auto x = member(row[j], b);
        runs[b].bits[j] = x;
        runs[b].begin[j] = n;
        n += ops::bit_count(x);
      });
      scan[b / 2] |= n << (16 * (b % 2));
    });
    auto a = scan[0], b = scan[1];
    ops::lane_prefix_incl_each<32, 2>(scan);
    const unsigned end0 = ops::lane_broadcast(scan[0], 31);
    const unsigned end1 = ops::lane_broadcast(scan[1], 31);
    totals = {end0 & 65535, end0 >> 16, end1 & 65535, end1 >> 16};
    scan[0] -= a;
    scan[1] -= b;
    static_for<4>([&](auto i) {
      const unsigned before = (scan[i / 2] >> (16 * (i % 2))) & 65535;
      static_for<4>([&](auto j) { runs[i].begin[j] += before; });
    });
    return totals;
  }
};
}  // namespace fsla::carry::blackwell
