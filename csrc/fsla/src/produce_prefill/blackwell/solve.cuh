// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A token's rows, solved and quantized in one thread from 16-word chunks (docs/guides/blackwell/producer.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "common/atoms/address.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/reduce.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"
#include "common/produce/solve.cuh"
#include "common/static_for.cuh"
#include "produce_prefill/blackwell/place.cuh"
#include "produce_prefill/blackwell/storage.cuh"

namespace fsla::produce_prefill::blackwell {

using Chunk = ops::TensorRun;
inline constexpr int kChunk = Layout::kChunk;
using produce::kSweepCap;
using produce::kLog2e;
using produce::kDigits;
using produce::kByteOfEach;
using produce::rounded_digit;
using produce::softplus;
using produce::kRound;
//: FIXED by fp32's unit staying 1 from 2^23 to 2^24: a signed residue added at their middle keeps its low byte.
inline constexpr float kRoundSigned = 12582912.0f;
//: FIXED by the u8 rows' largest digit and the lo plane's scale (docs/specs/precision/lo-plane.md).
inline constexpr float kResidues = 254.0f;
//: FIXED by a routing tile's 64 tokens of 16-byte lines and a mask word's 32 tokens.
inline constexpr int kTileTokens = Layout::kRowTokens, kWordTokens = 32;

//: A solver thread's token: where its lines go and whether the call has it.
struct Token {
  int token;
  unsigned plane, word;
  float digits;  //: 255 where the call has the token, 0 past its tokens
  bool output, stored, first,
      worded;  //: In the output, in the digit tile, first lane, in the mask.

  __device__ static Token of(const Arguments& args, const Place& at, int warp, int lane) {
    const int base = at.token + warp / kBlockWarps * Layout::kBlockTokens
                     + warp % kBlockWarps * ops::kBallotLanes;
    const int token = base + lane;
    const unsigned tiled =
        (static_cast<unsigned>(args.tokens) + kTileTokens - 1) / kTileTokens * kTileTokens;
    const bool live = token < args.input_tokens;
    return {token,
            static_cast<unsigned>(at.batch * args.heads + at.head),
            static_cast<unsigned>(base / kWordTokens),
            live ? kDigits : 0.0f,
            token < args.tokens,
            static_cast<unsigned>(token) < tiled,
            lane == 0,
            base < args.tokens};
  }
};

//: One compiled segment of `[First, Last)` by a warp-uniform index, reached through ordered comparisons.
template <int First, int Last, class Body>
__device__ __forceinline__ void segment_between(int index, Body& body) {
  if constexpr (Last - First == 1) {
    body(std::integral_constant<int, First>{});
  } else {
    constexpr int kMiddle = (First + Last) / 2;
    if (index < kMiddle) {
      segment_between<First, kMiddle>(index, body);
    } else {
      segment_between<kMiddle, Last>(index, body);
    }
  }
}

template <int Count, class Body>
__device__ __forceinline__ void segment_of(int index, Body&& body) {
  if (static_cast<unsigned>(index) >= static_cast<unsigned>(Count)) __trap();
  segment_between<0, Count>(index, body);
}

//: What a solver thread holds: a tile's rows as 16-word chunks, and its token's gains for the head.
struct Held {
  Chunk chunk[Layout::kChunks];
  float gain[Layout::kMaxGains];

  __device__ __forceinline__ float factor(int slot) const {
    float value = 1.0f;
    if (slot >= 0)
      segment_of<Layout::kMaxGains>(slot, [&](auto k) { value = gain[decltype(k)::value]; });
    return value;
  }
};

//: A row as its solve reads it.
struct Job {
  RowTarget target;
  int row, chunks, valid, aligned;

  __device__ static Job of(const Arguments& args, int row) {
    const int width = args.layout.row[row].width;
    const auto target = args.target[row];
    const int chunks = Layout::chunks(width);
    return {target, row, chunks, width - (chunks - 1) * kChunk,
            args.aligned[target.level] / kChunk};
  }
};

//: A row's logits past its logical width are absent from its solve.
__device__ __forceinline__ void mask_tail(Chunk& x, int valid) {
  static_for<kChunk>([&](auto i) {
    constexpr int kAt = decltype(i)::value;
    x.values[kAt] = kAt < valid ? x.values[kAt] : -INFINITY;
  });
}

//: The held words of a row: its chunks a compiled segment each, its tail masked at the hand-over.
struct InRegisters {
  Held& held;
  int slot;

  //: Held rows have increasing, disjoint slot ranges. Once a row finishes, the next row can
  //: use slot zero for its first chunk and read it directly on every pass.
  __device__ __forceinline__ InRegisters(Held& rows, int start) : held(rows), slot(start) {
    segment_of<Layout::kChunks>(slot,
                                [&](auto m) { held.chunk[0] = held.chunk[decltype(m)::value]; });
  }

  template <class Body>
  __device__ __forceinline__ void each(const Job& job, Body&& body) {
    body(held.chunk[0], 0);
#pragma unroll 1
    for (int j = 1; j < job.chunks; ++j)
      segment_of<Layout::kChunks - 1>(slot + j - 1,
                                      [&](auto m) { body(held.chunk[decltype(m)::value + 1], j); });
  }
};

//: A row swept where its sums are: a chunk loaded while the one before it is consumed, its last chunk masked
//: where the row ends inside it.
struct InTensor {
  ops::TensorAddress first;

  __device__ __forceinline__ Chunk load(int j, int chunks) const {
    return ops::read_tensor_run(first + (j < chunks ? j : chunks - 1) * kChunk);
  }

  template <class Body>
  __device__ __forceinline__ void each(const Job& job, Body&& body) {
    const int whole = job.chunks - (job.valid < kChunk);
    Chunk even = load(0, job.chunks), odd;
#pragma unroll 1
    for (int j = 0; j < whole; j += 2) {
      ops::tensor_reads_done();
      odd = load(j + 1, job.chunks);
      body(even, j);
      ops::tensor_reads_done();
      even = load(j + 2, job.chunks);
      if (j + 1 < whole) body(odd, j + 1);
    }
    if (whole < job.chunks) {
      Chunk tail = load(whole, job.chunks);
      ops::tensor_reads_done();
      mask_tail(tail, job.valid);
      body(tail, whole);
    }
    ops::tensor_reads_done();
  }
};

//: A chunk's lines: its digits and their residues, and the row's count of the token's live digits.
struct Lines {
  uint4 digits, residues;
  unsigned live;
};

template <int Residues>
struct Row {
  //: The largest of a chunk and `least`, on four chains from it.
  __device__ __forceinline__ static float greatest(const Chunk& x, float least) {
    float m[4];
    static_for<4>([&](auto g) {
      constexpr int kAt = 4 * decltype(g)::value;
      m[decltype(g)::value] =
          fmaxf(fmaxf(fmaxf(fmaxf(least, x.values[kAt]), x.values[kAt + 1]), x.values[kAt + 2]),
                x.values[kAt + 3]);
    });
    return fmaxf(fmaxf(m[0], m[1]), fmaxf(m[2], m[3]));
  }

  //: The warp's mask words of a row's chunk: where they go and whether its first lane stores them.
  struct Words {
    std::uint32_t* base;
    unsigned first;
    bool stored;

    __device__ static Words of(const Arguments& args, const Job& job, const Token& at, int j) {
      const unsigned side = job.target.side;
      const unsigned words = (static_cast<unsigned>(args.tokens) + kWordTokens - 1) / kWordTokens;
      const unsigned plane = side == 0 ? at.plane : (side - 1) * args.batch * args.heads + at.plane;
      return {args.level[job.target.level].mask[side != 0],
              (plane * words + at.word) * args.aligned[job.target.level] + j * kChunk,
              at.first && at.worded};
    }
  };

  struct Coefficient {
    float unit;
    bool active;
  };

  //: @region quantize
  //: Sixteen values of a row's largest as 1, four at a time: their digits, the token's residues and, of a level that
  //: can make zeros, each digit's mask word of the warp, stored as it is made.
  template <bool Masked, class Value>
  __device__ __forceinline__ static void quantize(const Token& at, const Words& words, Lines& out,
                                                  Value&& value) {
    unsigned digits[kChunk / 4], residues[kChunk / 4] = {};
    static_for<kChunk / 4>([&](auto g) {
      constexpr int kGroup = decltype(g)::value, kAt = 4 * kGroup;
      float d[4];
      bool active[4];
      static_for<4>([&](auto i) {
        constexpr int kOf = decltype(i)::value;
        const auto coefficient = value(std::integral_constant<int, kAt + kOf>{});
        const float y = coefficient.unit;
        if constexpr (Masked) active[kOf] = coefficient.active && at.digits != 0.0f;
        d[kOf] = rounded_digit(y, at.digits);
        if constexpr (Residues != 0) {
          const float r = fmaf(fmaf(y, at.digits, kRound - d[kOf]), kResidues, kRoundSigned);
          residues[kGroup] |= (__float_as_uint(r) & 0xffu) << (8 * kOf);
        }
      });
      digits[kGroup] = ops::pack_byte4(__float_as_uint(d[0]), __float_as_uint(d[1]),
                                       __float_as_uint(d[2]), __float_as_uint(d[3]), kByteOfEach);
      if constexpr (Masked) {
        unsigned word[4];
        static_for<4>([&](auto i) {
          const bool on = active[decltype(i)::value];
          word[decltype(i)::value] = ops::lane_ballot(on);
          out.live += on ? 1u : 0u;
        });
        ops::store_global_u128_if(ops::gather_wide(words.base, words.first + kAt, sizeof(unsigned)),
                                  uint4{word[0], word[1], word[2], word[3]}, words.stored);
      }
    });
    out.digits = {digits[0], digits[1], digits[2], digits[3]};
    out.residues = {residues[0], residues[1], residues[2], residues[3]};
  }

  //: A side's plane of a level: the write's of the token's head, or a read term's.
  struct Plane {
    unsigned kind, index;

    __device__ static Plane of(const Arguments& args, const Token& at, int side) {
      return {side != 0, side == 0 ? at.plane : at.plane * args.terms + (side - 1)};
    }
  };

  template <class Store>
  __device__ __forceinline__ static void each_side(const Job& job, Store&& store) {
    store(static_cast<int>(job.target.side));
    unsigned pending = job.target.tied;
#pragma unroll 1
    while (pending != 0) {
      store(1 + ops::lowest_set_raw(pending));
      pending &= pending - 1;
    }
  }

  //: @region store
  //: A single chunk at width 16, otherwise two consecutive chunks on the odd visit.
  __device__ __forceinline__ static void store(const Arguments& args, const Job& job,
                                               const Token& at, const Lines& out, int j,
                                               Lines& previous) {
    const auto& level = args.level[job.target.level];
    const unsigned tiles = (static_cast<unsigned>(args.tokens) + kTileTokens - 1) / kTileTokens;
    const bool single = job.aligned == 1;
    const bool paired = (j & 1) != 0;
    each_side(job, [&](int side) {
      const auto plane = Plane::of(args, at, side);
      const unsigned token = plane.index * tiles * kTileTokens + at.token;
      const unsigned line = token * job.aligned + (j & ~1u);
      const auto emit = [&](void* base, uint4 lo, uint4 hi) {
        void* address = ops::gather_wide(base, line, sizeof(uint4));
        ops::store_global_u128_if(address, hi, at.stored && single);
        ops::store_global_u256_if(address, lo, hi, at.stored && paired);
      };
      emit(level.digits[plane.kind], previous.digits, out.digits);
      if constexpr (Residues != 0) emit(level.lo[plane.kind], previous.residues, out.residues);
    });
    previous.digits = out.digits;
    if constexpr (Residues != 0) previous.residues = out.residues;
  }

  //: A chunk past the row's logical width, up to its aligned width: zero lines and zero mask words.
  __device__ __forceinline__ static void store_zeros(const Arguments& args, const Job& job,
                                                     const Token& at, int j, Lines& previous) {
    store(args, job, at, Lines{}, j, previous);
    if (job.target.code == kSoftmax) return;
    const auto words = Words::of(args, job, at, j);
    static_for<kChunk / 4>([&](auto g) {
      ops::store_global_u128_if(
          ops::gather_wide(words.base, words.first + 4 * decltype(g)::value, sizeof(unsigned)),
          uint4{0u, 0u, 0u, 0u}, words.stored);
    });
  }

  //: A row's scale into each plane it is stored in, a term's first level times the term's gain.
  __device__ __forceinline__ static void scale(const Arguments& args, const Job& job,
                                               const Token& at, const Held& held, float value) {
    const auto& level = args.level[job.target.level];
    if constexpr (Residues != 0) {
      const int slot = args.maximum_slot[job.target.side];
      if (job.target.level == 0 && slot >= 0) {
        const unsigned index = (at.plane * args.maximum_count + slot) * args.tokens + at.token;
        ops::store_global_u32_if(ops::gather_wide(args.maxima, index, sizeof(float)),
                                 __float_as_uint(at.token < args.input_tokens ? value : 0.0f),
                                 at.output);
      }
    }
    each_side(job, [&](int side) {
      const auto plane = Plane::of(args, at, side);
      const float gain = job.target.level == 0 ? held.factor(args.gain_slot[side]) : 1.0f;
      ops::store_global_u32_if(
          ops::gather_wide(level.scale[plane.kind], plane.index * args.tokens + at.token,
                           sizeof(float)),
          __float_as_uint(at.token < args.input_tokens ? value * gain : 0.0f), at.output);
    });
  }

  //: @region solve
  template <class Access>
  __device__ __forceinline__ static void run(const Arguments& args, const Job& job, const Token& at,
                                             const Held& held, Access access) {
    const bool masked = job.target.code != kSoftmax;
    Lines out{}, previous{};
    float top = -INFINITY;
    access.each(job, [&](Chunk& x, int) { top = greatest(x, ops::opaque(top)); });

    //: Sparse sweeps revisit the same logits. Center the held ones once in their own registers.
    //: A fresh tensor load still needs the original maximum on each visit.
    if constexpr (std::is_same_v<Access, InRegisters>) {
      if (masked) {
        access.each(job, [&](Chunk& x, int) {
          const float most = ops::opaque(top);
          static_for<kChunk>([&](auto i) { x.values[decltype(i)::value] -= most; });
        });
      }
    }
    const auto sparse_origin = [&]() {
      return std::is_same_v<Access, InRegisters> ? 0.0f : ops::opaque(top);
    };
    float value = 0.0f;
    if (job.target.code == kSoftmax) {
      float sum[4] = {};
      access.each(job, [&](Chunk& x, int j) {
        //: The largest is taken off first: its product with log2(e) alone would round a large common shift into the row.
        const float most = ops::opaque(top);
        quantize<false>(at, Words{}, out, [&](auto i) {
          constexpr int kAt = decltype(i)::value;
          const float y = ops::exp2_approx((x.values[kAt] - most) * kLog2e);
          sum[kAt % 4] += y;
          return Coefficient{y, true};
        });
        store(args, job, at, out, j, previous);
      });
      value = ops::rcp_approx((sum[0] + sum[1]) + (sum[2] + sum[3]));
    } else if (job.target.code == kEntmax15) {
      //: Both sparse solves keep the threshold relative to the row maximum. A large common offset
      //: can otherwise round the threshold up to the maximum and empty the support.
      float threshold = -1.0f, held = 0.0f;
#pragma unroll 1
      for (int sweep = 0; sweep < kSweepCap; ++sweep) {
        float first[2] = {}, second[4] = {}, above[2] = {};
        access.each(job, [&](Chunk& x, int) {
          const float most = sparse_origin(), cut = ops::opaque(threshold);
          static_for<kChunk>([&](auto i) {
            constexpr int kAt = decltype(i)::value;
            const float t = fmaxf(x.values[kAt] - most - cut, 0.0f);
            first[kAt % 2] += t;
            second[kAt % 4] = fmaf(t, t, second[kAt % 4]);
            above[kAt % 2] += t > 0.0f ? 1.0f : 0.0f;
          });
        });
        //: The exact threshold of the logits above this one: the root of their squares' sum at 4.
        const float t1 = first[0] + first[1];
        const float t2 = (second[0] + second[1]) + (second[2] + second[3]);
        const float count = above[0] + above[1];
        //: Every token's count is its last sweep's: each set is the one its threshold was solved on, and exact.
        if (!ops::lane_any(count != held)) break;
        held = count;
        const float root = ops::sqrt_approx(fmaxf(fmaf(t1, t1, -count * (t2 - 4.0f)), 0.0f));
        threshold += (t1 - root) * ops::rcp_approx(count);
      }
      const float reach = -threshold, unit = ops::rcp_approx(reach);
      access.each(job, [&](Chunk& x, int j) {
        const float most = sparse_origin(), cut = ops::opaque(threshold);
        quantize<true>(at, Words::of(args, job, at, j), out, [&](auto i) {
          const float centered = x.values[decltype(i)::value] - most;
          const float t = fmaxf(centered - cut, 0.0f) * unit;
          return Coefficient{t * t, centered > cut};
        });
        store(args, job, at, out, j, previous);
      });
      value = 0.25f * reach * reach;
    } else {
      float threshold = -1.0f;
      int held = 0;
#pragma unroll 1
      for (int sweep = 0; sweep < kSweepCap; ++sweep) {
        float first[2] = {};
        int above = 0;
        access.each(job, [&](Chunk& x, int) {
          const float most = sparse_origin(), cut = ops::opaque(threshold);
          static_for<kChunk>([&](auto i) {
            constexpr int kAt = decltype(i)::value;
            const float t = fmaxf(x.values[kAt] - most - cut, 0.0f);
            first[kAt % 2] += t;
            above += t > 0.0f;
          });
        });
        if (!ops::lane_any(above != held)) break;
        held = above;
        threshold += (first[0] + first[1] - 1.0f) * ops::rcp_approx(static_cast<float>(above));
      }
      const float reach = -threshold, unit = ops::rcp_approx(reach);
      access.each(job, [&](Chunk& x, int j) {
        const float most = sparse_origin(), cut = ops::opaque(threshold);
        quantize<true>(at, Words::of(args, job, at, j), out, [&](auto i) {
          const float centered = x.values[decltype(i)::value] - most;
          return Coefficient{fmaxf(centered - cut, 0.0f) * unit, centered > cut};
        });
        store(args, job, at, out, j, previous);
      });
      value = reach;
    }

    scale(args, job, at, held, value);
#pragma unroll 1
    for (int j = job.chunks; j < job.aligned; ++j) store_zeros(args, job, at, j, previous);
    //: @region density
    if (masked)
      ops::fan_in_count_if(args.writer_counts(at.plane) + job.row, ops::lane_sum(out.live),
                           at.first);
  }
};

//: @region values
//: A token's value channels: a chunk's sums rounded to BF16 pairs and stored token-major.
template <class Access>
__device__ __forceinline__ void store_values(const Arguments& args, const Place& place,
                                             const Token& at, Access access) {
  const int chunks = Layout::chunks(args.channels);
  const Job job{{}, 0, chunks, kChunk, chunks};
  const bool wide = args.channels % 8 == 0;
  const unsigned token = static_cast<unsigned>(place.batch) * args.tokens + at.token;
  const unsigned row = (token * args.heads + place.head) * (args.channels / 2);
  const auto pairs_at = [&](unsigned pair) {
    return ops::gather_wide(args.values, row + pair, sizeof(unsigned));
  };
  access.each(job, [&](Chunk& x, int j) {
    unsigned pair[kChunk / 2];
    static_for<kChunk / 2>([&](auto p) {
      constexpr int kAt = decltype(p)::value;
      pair[kAt] = ops::pack_bf16x2(x.values[2 * kAt], x.values[2 * kAt + 1]);
    });
    const int first = j * kChunk / 2, pairs = args.channels / 2;
    if (wide) {
      ops::store_global_u128_if(pairs_at(first + 4), uint4{pair[4], pair[5], pair[6], pair[7]},
                                at.output && first + 4 < pairs);
      ops::store_global_u128_if(pairs_at(first), uint4{pair[0], pair[1], pair[2], pair[3]},
                                at.output);
    } else {
      static_for<kChunk / 2>([&](auto p) {
        constexpr int kAt = decltype(p)::value;
        ops::store_global_u32_if(pairs_at(first + kAt), pair[kAt],
                                 at.output && first + kAt < pairs);
      });
    }
  });
}

}  // namespace fsla::produce_prefill::blackwell
