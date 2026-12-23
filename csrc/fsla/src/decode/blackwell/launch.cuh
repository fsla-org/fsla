// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "plan/decode_arms.h"

namespace fsla::decode::blackwell {

using Layout = plan::DecodeLayout;

//: FIXED by the family spec's one role of sixteen warps (docs/specs/kernels/decode/blackwell.md#roles).
inline constexpr int kWarps = 16, kLanes = 32, kThreads = kWarps * kLanes;

//: A lane handles eight channels. The smallest power-of-two group that fits the page
//: keeps the warp's pieces aligned even when only twelve lanes hold channels.
template <int Channels>
struct Piece {
  static constexpr int kBits = Channels == plan::kDecodeWidths[0]   ? 3
                               : Channels == plan::kDecodeWidths[1] ? 2
                                                                    : 1;
  static constexpr unsigned kGroup = kLanes >> kBits;
};

//: FIXED by the tile-major routing contract: a chunk is 16 digits of one token's row, and a plane's next chunk a line on.
inline constexpr int kChunkBits = 4, kChunkBytes = 1 << kChunkBits, kLineBytes = 1024;
//: The warp that turns counts into shares, clear of the warps short tables take from either end.
inline constexpr unsigned kSharer = kWarps / 2;
//: FIXED by the widest shared access: a table starts on 16 bytes.
inline constexpr unsigned kTableAlign = 16;

//: A set's levels WIDEST FIRST, each a run of chunks: every run starts on a multiple of its length, so none crosses a warp.
//: `first` and `shift` index chunks by place. `digit_base` gives each level's first digit by storage position.
struct Placement {
  unsigned chunks, stride_bits, most;
  unsigned first[Layout::kMaxLevels], shift[Layout::kMaxLevels], digit_base[Layout::kMaxLevels];
  int storage[Layout::kMaxLevels];

  static constexpr Placement of(const int (&bits)[Layout::kMaxLevels], int depth) {
    Placement out{};
    for (int place = 0; place < depth; ++place) {
      int widest = -1;
      for (int at = 0; at < depth; ++at) {
        bool taken = false;
        for (int before = 0; before < place; ++before) taken |= out.storage[before] == at;
        if (!taken && (widest < 0 || bits[at] > bits[widest])) widest = at;
      }
      out.storage[place] = widest;
      out.first[place] = out.chunks;
      out.digit_base[widest] = out.chunks << kChunkBits;
      out.shift[place] = static_cast<unsigned>(bits[widest] - kChunkBits);
      out.chunks += 1u << out.shift[place];
    }
    out.most = 1u << out.shift[0];
    while ((1u << out.stride_bits) < out.chunks) ++out.stride_bits;
    return out;
  }
};

//: A visit's tables, their byte offsets in the staging tile. The rows and the lists are laid a level after another in the order
//: of its places, a level's sets one after another; the masks a chunk after another, a chunk's sets side by side.
struct Tables {
  unsigned rows, lists, masks, words, counts, scales, values, drops, records, bytes;

  static constexpr Tables of(const Placement& place, unsigned sets, unsigned channels) {
    Tables out{};
    const auto take = [&](unsigned bytes) {
      const unsigned at = out.bytes;
      out.bytes += (bytes + kTableAlign - 1) & ~(kTableAlign - 1);
      return at;
    };
    out.rows = take(sets * place.chunks * kChunkBytes);
    out.lists = take(sets * place.chunks * kChunkBytes);
    out.masks = take(((sets + 1) & ~1u) * place.chunks * sizeof(std::uint32_t));
    out.words = take(place.chunks * kChunkBytes * sizeof(std::uint32_t));
    out.counts = take(sets * Layout::kMaxLevels * sizeof(std::uint32_t));
    out.scales = take(sets * Layout::kMaxLevels * sizeof(float));
    out.values = take(channels * sizeof(__nv_bfloat16));
    out.drops = take(sets * sizeof(std::uint32_t));
    out.records = take((sets + 1) * sizeof(uint4));
    return out;
  }
};

//: WHAT ONE WARP BRINGS OF A TOKEN: a level's rows of the write, or of a run of the read terms, a chunk a lane, and the scales
//: of `scaled` sets. Lane l's chunk is line `head * lines + l` of `rows` and lands `l` chunks past `rows_at`.
struct Job {
  const std::uint8_t* rows;
  const float* scales;

  struct alignas(8) Copies {
    std::uint16_t lines, rows_at, scales_at;
    std::uint8_t planes, lanes;
  };

  Copies copies;
  std::uint8_t scaled;
  std::uint8_t chunk_bits, set, first, storage;
};

//: FIXED by the contract: a write's warp a level, and the widest level's rows of the most terms.
inline constexpr int kTermJobs = (Layout::kMostTerms << (Layout::kMostBits - kChunkBits)) / kLanes,
                     kMostJobs = Layout::kMaxLevels * (1 + kTermJobs);

//: A set bit guarantees the warp has at least one iteration of that step.
enum Step : std::uint8_t {
  kRows = 1,
  kValues = 2,
  kDrops = 4,
  kShares = 8,
  kDigits = 16,
  kWords = 32
};

struct Task {
  std::uint8_t steps, drops_at, drops_pair, digits_at, digits_pair;
};

struct Arguments {
  Job jobs[kMostJobs];
  Task tasks[kWarps];
  unsigned job_count;
  unsigned pairs, drops_step, digits_step, mask_row;
  unsigned digits, set_chunks;
  const __nv_bfloat16* values;
  std::uint8_t* state;
  //: a write head's joint row, its channels' sums then its mass, and the CTAs that have added into it
  float* joint;
  int* arrivals;
  __nv_bfloat16* out;
  float unit, eps;
  unsigned heads, ctas;
  //: `heads` over `ctas` whole and left over, and 2^32 over `ctas`: a CTA's stretch and a visit's cut need no division
  unsigned quotient, remainder, reciprocal;
  unsigned channels, sets;
  Placement place;
  Tables at;
  int bits[Layout::kMaxLevels];
  unsigned atom_bits, head_inverse;
  unsigned inverse[1 << Layout::kMostBits];
};

template <int Channels, int Depth, int Stamp>
cudaError_t launch(const Arguments& args, bool dependent, cudaStream_t stream);

}  // namespace fsla::decode::blackwell
