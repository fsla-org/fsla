// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A warp's pieces of a visit, from the tables to the lane's sums and the updated state.
#pragma once

#include "common/resource/stage.cuh"
#include "common/state_page.cuh"
#include "common/static_for.cuh"
#include "decode/blackwell/lists.cuh"

namespace fsla::decode::blackwell {

//: A lane accumulates eight channels of a leaf and its mass across the warp's pieces.
struct Sums {
  float value[8], mass;
};

//: @region walk
template <int Channels, int Depth, int Stamp>
struct Walk {
  using Page = state_page::Layout<Channels>;
  static constexpr int kPieceBits = Lists<Channels, Depth, Stamp>::kPieceBits;
  static constexpr unsigned kPiece = 1u << kPieceBits, kGroup = kLanes / kPiece;
  //: Each lane has a private hi, lo and tail slot. Only a leaf's first lane copies its tail.
  static constexpr unsigned kHi = kLanes * 16, kLo = kLanes * 8, kSlot = kHi + 2 * kLo;
  static constexpr unsigned kSlots = 4, kAhead = 2, kRing = kSlots * kSlot;
  using Slots = resource::Stages<kSlots>;
  static constexpr unsigned kSums = kThreads * sizeof(Sums);

  struct Deal {
    unsigned end, bias, last, counts;
    float factor;
  };

  //: Lane s holds set s for this warp. Each length is at most 2^31 even when the starts wrap.
  //: Containment removes work only after taking the warp's position in the original deal.
  __device__ __forceinline__ static Deal deal(const Arguments& args, ops::SmemAddr table,
                                              unsigned lane, unsigned warp) {
    const unsigned s = min(lane, args.sets);
    const uint4 rec = ops::load_shared_vec16(table + args.at.records + 16u * s);
    const unsigned next = ops::lane_broadcast(rec.x, static_cast<int>(min(lane + 1u, kLanes - 1u)));
    const unsigned length = next - rec.x;
    const unsigned drops =
        ops::load_shared_u32_if(table + args.at.drops + 4u * lane, lane < args.sets);
    const unsigned skip = (warp - rec.x) & (kWarps - 1);
    const bool keep = lane < args.sets && (~drops & ((1u << lane) - 1u)) == 0;
    const unsigned n = keep ? (length + kWarps - 1u - skip) / kWarps : 0;
    const unsigned end = static_cast<unsigned>(ops::lane_prefix_incl<kLanes>(static_cast<int>(n)));
    const unsigned first = rec.z & ~(kPiece - 1u);
    const unsigned bias = first + (skip - (end - n) * kWarps) * kPiece;
    const unsigned last = rec.z + (length - 1u) * kPiece;
    float factor = 1.0f;
    static_for<Depth>([&](auto k) {
      constexpr unsigned kLevel = decltype(k)::value;
      factor *= ops::load_shared_f32_if(table + args.at.scales + 16u * lane + 4u * kLevel,
                                        lane < args.sets);
    });
    return {end, bias, last, rec.w, factor};
  }

  //: Form the three bases once in the lane that enumerates the leaf. They stay
  //: in six registers across the batch. The channel lanes fetch the appropriate
  //: base by shuffle, both for staging and for the store of a written leaf.
  struct Bases {
    std::uint64_t hi, lo, tail;

    __device__ __forceinline__ static Bases of(void* state, unsigned index) {
      void* page = ops::gather_wide(state, index / state_page::kLeaves, Page::kAtom);
      const int row = static_cast<int>(index % state_page::kLeaves);
      return {reinterpret_cast<std::uint64_t>(ops::gather_ptr(page, Page::hi(row))),
              reinterpret_cast<std::uint64_t>(ops::gather_ptr(page, Page::lo(row))),
              reinterpret_cast<std::uint64_t>(ops::gather_ptr(page, Page::tail(row)))};
    }
  };

  struct Leaf {
    unsigned sets, digit[Depth];
    Bases bases;
  };

  //: A batch of 32 leaves. Each lane finds its piece's set in the warp's inclusive ends, then
  //: divides its leaf rank by the live counts, innermost first. Inactive lanes use a valid rank.
  __device__ __forceinline__ static Leaf enumerate(const Arguments& args, ops::SmemAddr table,
                                                   void* state, Deal mine, unsigned lane,
                                                   unsigned begin, unsigned count) {
    const unsigned piece = lane >> kPieceBits;
    const unsigned rank = begin + min(piece, count - 1u);
    //: Each byte counts ends at or before that piece. A set contributes one
    //: to every byte from its end on. At most 32 terms can reach a byte.
    constexpr unsigned kOnes = 0x01010101u;
    const unsigned end = max(mine.end, begin) - begin;
    const unsigned suffix = kOnes << (8u * (end & 3u));
    const auto counts_at = [&](unsigned first) {
      return ops::lane_sum(end < first ? kOnes : end < first + 4u ? suffix : 0u);
    };
    const unsigned offset = rank - begin;
    unsigned lo = counts_at(0), hi = 0;
    if constexpr (kGroup >= 8) hi = counts_at(4);
    if constexpr (kGroup == 16) {
      const unsigned third = counts_at(8), fourth = counts_at(12);
      lo = offset < 8 ? lo : third;
      hi = offset < 8 ? hi : fourth;
    }
    const int set = static_cast<int>(ops::prmt(lo, hi, kGroup == 16 ? offset & 7u : offset) & 255u);

    const unsigned counts = ops::lane_broadcast(mine.counts, set);
    const unsigned at =
        ops::lane_broadcast(mine.bias, set) + rank * (kWarps * kPiece) + lane % kPiece;
    const unsigned last = ops::lane_broadcast(mine.last, set);
    const bool real = piece < count && at <= last;

    unsigned q = real ? at : 0u;
    unsigned ranks[Depth];
    Leaf leaf{};
    unsigned sets = ~0u, index = 0;
    static_for<Depth>([&](auto i) {
      constexpr int k = Depth - 1 - decltype(i)::value;
      unsigned digit = q;
      if constexpr (k != 0) {
        const unsigned n = ((counts >> (8 * k)) & 255u) + 1u;
        const unsigned inverse = args.inverse[n - 1u];
        //: Only a four-level rank can use all 32 bits. Its provisional quotient
        //: may be one low. At every other step q has at most 24 bits.
        static_assert(Layout::kMaxLevels == 4 && Layout::kMostBits == 8);
        if constexpr (k == Layout::kMaxLevels - 1) {
          const unsigned low = __umulhi(q, inverse);
          const unsigned rem = q - low * n;
          q = low + static_cast<unsigned>(rem >= n);
          digit = rem >= n ? rem - n : rem;
        } else {
          //: Write n * inverse = 2^32 - r, with 1 <= r <= n <= 256.
          //: Since (q+1) * r <= 2^32, the scaled product lies in [q/n, (q+1)/n).
          const unsigned next = __umulhi(q + 1u, inverse);
          digit = q - next * n;
          q = next;
        }
      }
      ranks[k] = digit;
    });
    static_for<Depth>([&](auto i) {
      constexpr int k = Depth - 1 - decltype(i)::value;
      const unsigned base = args.place.digit_base[k];
      leaf.digit[k] =
          ops::load_shared_u8(table + args.at.lists + args.sets * base
                              + (static_cast<unsigned>(set) << args.bits[k]) + ranks[k]);
      sets &= ops::load_shared_u32(table + args.at.words + 4u * (base + leaf.digit[k]));
    });
    static_for<Depth>([&](auto i) {
      constexpr int k = decltype(i)::value;
      index = (index << args.bits[k]) | leaf.digit[k];
    });
    leaf.sets = real && (sets & ((1u << set) - 1u)) == 0 ? sets : 0u;
    leaf.bases = Bases::of(state, index);
    return leaf;
  }

  struct Weights {
    float write, read;
  };

  //: Each lane advances through its own contributing products in order. A lane that has
  //: exhausted its bits still participates in the other lanes' shuffles.
  __device__ __forceinline__ static Weights weights(const Arguments& args, ops::SmemAddr table,
                                                    Leaf leaf, float factor) {
    Weights out{};
    unsigned bits = leaf.sets;
#pragma unroll 1
    while (ops::lane_any(bits != 0)) {
      const int set = ops::lowest_set_raw(bits ? bits : 1u);
      const float scale = ops::lane_broadcast(factor, set);
      //: Four bytes multiply exactly in u32. Normalize before applying the scale
      //: so the digit unit alone cannot underflow a representable coefficient.
      static_assert(Layout::kMaxLevels * sizeof(std::uint8_t) <= sizeof(unsigned));
      unsigned digits = 1;
      static_for<Depth>([&](auto i) {
        constexpr int k = decltype(i)::value;
        const unsigned index =
            args.sets * args.place.digit_base[k] + (static_cast<unsigned>(set) << args.bits[k]);
        digits *= ops::load_shared_u8(table + args.at.rows + index + leaf.digit[k]);
      });
      const float product = (static_cast<float>(digits) * args.unit) * scale;
      if (bits & 1u) out.write = product;
      if (set != 0) out.read += product;
      bits &= bits - 1u;
    }
    return out;
  }

  struct Record {
    Bases bases;
    int from;
    unsigned channel;

    __device__ __forceinline__ void* select(std::uint64_t base) const {
      return reinterpret_cast<void*>(ops::lane_broadcast(base, from));
    }

    __device__ __forceinline__ void* hi() const {
      return ops::gather_ptr(select(bases.hi), 2u * channel);
    }

    __device__ __forceinline__ void* tail() const { return select(bases.tail); }

    __device__ __forceinline__ void* lo() const {
      return ops::gather_ptr(select(bases.lo), channel);
    }
  };

  __device__ __forceinline__ static int source(unsigned j, unsigned lane) {
    return static_cast<int>(j * kPiece + lane / kGroup);
  }

  __device__ __forceinline__ static void issue(ops::SmemAddr slot, unsigned lane, unsigned j,
                                               Leaf leaf) {
    const int from = source(j, lane);
    const unsigned sets = ops::lane_broadcast(leaf.sets, from);
    const Record r{leaf.bases, from, lane % kGroup * 8u};
    ops::stage_run_if<8>(slot + kHi + kLo + 8u * lane, r.tail(), sets != 0 && r.channel == 0);
    ops::stage_tile_if(slot + 16u * lane, r.hi(), sets != 0 && r.channel < Channels);
    if (ops::lane_any((sets & 1u) != 0))
      ops::stage_run_if<8>(slot + kHi + 8u * lane, r.lo(),
                           (sets & 1u) != 0 && r.channel < Channels);
  }

  __device__ __forceinline__ static void store(Record r, bool live, float mass,
                                               const float (&v)[8]) {
    float top = 0.0f;
    static_for<8>([&](auto i) { top = fmaxf(top, fabsf(v[decltype(i)::value])); });
    top = fmaxf(top, ops::lane_xor(top, 1));
    top = fmaxf(top, ops::lane_xor(top, 2));
    const int exponent = state_page::group_exponent(top);
    unsigned packed = static_cast<unsigned>(exponent) & 255u;
    //: One exponent byte per four lanes. The 96-channel group's fourth byte stays zero.
    if constexpr (kGroup >= 8) packed |= ops::lane_xor(packed, 4) << 8;
    if constexpr (kGroup == 16) packed |= ops::lane_xor(packed, 8) << 16;
    int m[8];
    static_for<8>([&](auto i) {
      constexpr int k = decltype(i)::value;
      m[k] = state_page::mantissa(v[k], exponent);
    });
    ops::store_global_u128_if(r.hi(), state_page::pack_hi8(m), live);
    ops::store_global_u64_if(r.lo(), state_page::pack_lo8(m), live);
    ops::store_global_u64_if(r.tail(), make_uint2(__float_as_uint(mass), packed),
                             live && r.channel == 0);
  }

  //: The tail is read by its issuer alone and broadcast from registers. A read-only
  //: piece uses zero low bytes. The sums see the deposit before its one s24 rounding.
  __device__ __forceinline__ static void consume(ops::SmemAddr slot, unsigned lane, unsigned j,
                                                 Leaf leaf, Weights coeff,
                                                 const unsigned (&values)[4], Sums& sums) {
    const int from = source(j, lane);
    const unsigned sets = ops::lane_broadcast(leaf.sets, from);
    const bool write = (sets & 1u) != 0;
    const bool deposit = ops::lane_any(write);
    const float w = ops::lane_broadcast(coeff.write, from);
    const float read = ops::lane_broadcast(coeff.read, from);
    const unsigned channel = lane % kGroup * 8u;
    ops::stage_wait<kAhead>();
    const uint2 own = ops::load_shared_u64(slot + kHi + kLo + 8u * lane);
    const uint4 hi = ops::load_shared_vec16(slot + 16u * lane);
    uint2 lo{};
    if (deposit) lo = ops::load_shared_u64(slot + kHi + 8u * lane);
    const uint2 word =
        make_uint2(ops::lane_broadcast(own.x, 0, kGroup), ops::lane_broadcast(own.y, 0, kGroup));
    const auto tail =
        state_page::tail_of(word, static_cast<int>(channel / state_page::kChannelGroup));
    const float scale = state_page::pow2(tail.e);
    //: A zero low byte can turn a negative mantissa into -2^23, which
    //: overflows FP32 at exponent 105. Full mantissas already meet this bound.
    const auto mantissa = [&](int c) {
      return static_cast<float>(max(state_page::mantissa8(hi, lo, c), -state_page::kMantissaMax));
    };
    float v[8];
    static_for<4>([&](auto i) {
      constexpr int k = 2 * decltype(i)::value;
      const float2 pair = ops::scale_f32x2(mantissa(k), mantissa(k + 1), scale);
      v[k] = pair.x;
      v[k + 1] = pair.y;
    });

    const float mass = tail.mass + w;
    if (deposit) {
      static_for<4>([&](auto i) {
        constexpr int k = decltype(i)::value;
        const unsigned pair = values[k];
        v[2 * k] = fmaf(w, ops::pair_lo(pair), v[2 * k]);
        v[2 * k + 1] = fmaf(w, ops::pair_hi(pair), v[2 * k + 1]);
      });
    }
    sums.mass = fmaf(read, mass, sums.mass);
    static_for<8>([&](auto i) {
      constexpr int k = decltype(i)::value;
      sums.value[k] = fmaf(read, v[k], sums.value[k]);
    });
    //: Live write digits select the full read even at zero scale. Only a nonzero deposit
    //: may re-encode the leaf, since rounding a zero group again can change its exponent.
    if (deposit)
      store(Record{leaf.bases, from, channel}, write && w != 0.0f && channel < Channels, mass, v);
  }

  __device__ __forceinline__ static Sums run(const Arguments& args, ops::SmemAddr table,
                                             ops::SmemAddr rings, unsigned thread, unsigned head) {
    Sums sums{};
    const unsigned lane = thread % kLanes, warp = thread / kLanes;
    //: The token is fixed over a visit. Hold the lane's eight channels across all pieces.
    const unsigned start = lane % kGroup * 8u;
    unsigned values[4];
    static_for<4>([&](auto i) {
      constexpr unsigned k = decltype(i)::value;
      values[k] = ops::load_shared_u32_if(table + args.at.values + 2u * start + 4u * k,
                                          start < args.channels);
    });
    const Deal mine = deal(args, table, lane, warp);
    const unsigned total = ops::lane_broadcast(mine.end, kLanes - 1);
    const ops::SmemAddr ring = rings + warp * kRing;
    void* state = args.state + ((static_cast<std::uint64_t>(head) * Page::kAtom) << args.atom_bits);

    //: Each warp owns its ring. Full batches end on a ring boundary, so the
    //: piece index within a batch selects the stage even across a carried pair.
    //: Empty commits advance the copy queue without writing a stage.
    static_assert(kGroup % kSlots == 0 && kAhead < kSlots);
    Leaf previous{};
    Weights held{};
#pragma unroll 1
    for (unsigned begin = 0; ops::lane_any(begin < total); begin += kGroup) {
      const unsigned count = min(total - begin, kGroup);
      const Leaf leaf = enumerate(args, table, state, mine, lane, begin, count);

      //: Keep the last kAhead pieces in flight across a batch boundary. Each
      //: leading commit lets the warp consume one of them at the usual wait
      //: depth. Commit even an empty group when the final batch is short.
#pragma unroll
      for (unsigned j = 0; j < kAhead; ++j) {
        bool live = true;
        if (j != 0) live = ops::lane_any(j < count);
        if (live) issue(ring + Slots::stage(j) * kSlot, lane, j, leaf);
        ops::stage_commit();
        if (begin != 0) {
          const unsigned last = kGroup - kAhead + j;
          consume(ring + Slots::stage(last) * kSlot, lane, last, previous, held, values, sums);
        }
      }

      const Weights coeff = weights(args, table, leaf, mine.factor);
      const unsigned stop = (total - begin > kGroup) ? kGroup - kAhead : count;
      unsigned j = 0;
#pragma unroll 2
      do {
        const unsigned next = j + kAhead;
        if (ops::lane_any(next < count)) issue(ring + Slots::stage(next) * kSlot, lane, next, leaf);
        ops::stage_commit();
        consume(ring + Slots::stage(j) * kSlot, lane, j, leaf, coeff, values, sums);
        ++j;
      } while (ops::lane_any(j < stop));
      previous = leaf;
      held = coeff;
    }
    return sums;
  }
};

}  // namespace fsla::decode::blackwell
