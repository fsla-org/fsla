// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Form BF16 coefficient panels from byte vectors and reusable FP32 products.
#pragma once

#include "common/carry/fold_tiles.cuh"
#include "common/carry/transfer.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"

namespace fsla::carry {

struct ByteOctet {
  uint2 a, b;

  __device__ static ByteOctet raw(uint2 word) {
    return {ops::byte_pairs(word.x), ops::byte_pairs(word.y)};
  }

  __device__ static ByteOctet exact(uint2 word) {
    const auto convert = [](unsigned v) {
      constexpr unsigned restore = 0x42804280u;
      const auto x = ops::scaled_byte_pairs(v);
      return make_uint2(ops::mul_bf16x2(x.x, restore), ops::mul_bf16x2(x.y, restore));
    };
    return {convert(word.x), convert(word.y)};
  }

  __device__ uint4 scale(unsigned f) const {
    return {ops::mul_bf16x2(a.x, f), ops::mul_bf16x2(a.y, f), ops::mul_bf16x2(b.x, f),
            ops::mul_bf16x2(b.y, f)};
  }
};

//: A power-of-two range starts at a subtree boundary. Refresh only
//: those FP32 products whose faster digits have wrapped. Position zero
//: seeds every ancestor, even for ranges starting inside a larger tile.
template <int Levels>
struct DigitPrefix {
  static constexpr int kParents = Levels > 2 ? Levels - 2 : 0;
  unsigned mask[kParents ? kParents : 1];
  float partial[kParents ? kParents : 1];

  template <class Sources>
  __host__ __device__ void bind(const Sources& src) {
    static_for<kParents>([&](auto i) { mask[i] = (1u << src[i].shift) - 1; });
  }

  template <int Count, class Digit>
  __host__ __device__ float parent(unsigned offset, float seed, const Digit& digit) {
    if constexpr (Count == 0)
      return seed;
    else {
      constexpr int i = Count - 1;
      if (!(offset & mask[i])) partial[i] = parent<i>(offset, seed, digit) * digit(i);
      return partial[i];
    }
  }

  template <class Digit>
  __host__ __device__ float product(unsigned offset, float seed, const Digit& digit) {
    if constexpr (Levels == 1)
      return seed;
    else
      return parent<kParents>(offset, seed, digit) * digit(Levels - 2);
  }
};

//: Bind the lane's physical K and the rank's digit origins once. Compress the
//: outside products from the slowest varying digit to the fastest.
template <int Levels, unsigned Share, bool Pair = false>
struct Expansion {
  static constexpr unsigned kMaxSpan =
      (2 * Share) * plan::CarryShapeLayout<Share>::kBanks / plan::CarryBlock::kStreamWarps;
  static constexpr unsigned kVectors = plan::fold_split(kMaxSpan) / 16;

  struct Outside {
    unsigned base, shift, mask;

    __host__ __device__ constexpr unsigned pair(unsigned first, unsigned width) const {
      return 0x11u * (first & 3u) + (((width >> shift) & mask) << 4);
    }

    //: Pack the byte indices for eight consecutive tuples in nibbles.
    //: Each projection is aligned to its extent within its containing octet.
    __host__ __device__ constexpr unsigned selectors(unsigned bits) const {
      const unsigned sequence = 0x76543210u >> (shift - bits);
      return (sequence & (0x11111111u * mask)) + 0x11111111u * (base & 7);
    }
  };

  unsigned leading = 0;
  Outside other[Levels > 1 ? Levels - 1 : 1]{};

  //: Transfer already owns every landing address. All outside rows
  //: have the same pitch and gather gap, independent of the leading width.
  __host__ __device__ void bind(const DigitLayout& layout, const DigitTransfer<Levels>& transfer,
                                unsigned digits, unsigned position, bool identity) {
    const unsigned gap = identity ? 0 : (position & ~3u) * 16;
    if constexpr (Pair && Levels > 2)
      picks[0] = unsigned(identity || plan::CarryShapeLayout<Share>::kBanks == 4) << 27;
    static_for<Levels>([&](auto i) {
      const auto shape = layout.axes[i];
      const auto origin = transfer.raw[i] + ((digits >> (8 * i)) & 15);
      if constexpr (i == Levels - 1) {
        const auto width = shape >> 24;
        leading = origin + position * width + (width < 32 ? gap : 0);
      } else
        other[i] = {origin + position * 16 + gap, (shape >> 7) & 15, shape & 127};
    });
  }

  //: Every outside projection fits within one aligned octet. Its first
  //: byte can be displaced by a sub-line origin or the rank's leaf cut.
  struct Captured {
    uint2 first, second;
    uint4 more[kVectors > 1 ? kVectors - 1 : 1];
    unsigned digits[Levels > 1 ? Levels - 1 : 1];
  };

  static constexpr unsigned kPitch = 2 * plan::CarryBlock::kPacket * sizeof(std::uint16_t);

  struct PanelVectors {
    unsigned first, second;
  };

  //: Rotate leaf offsets before adding any address. The arena can start
  //: in either half of a 32-leaf span, including in cluster memory.
  __host__ __device__ constexpr PanelVectors panel_vectors(unsigned delta) const {
    return {dst + delta + kPitch * rotation, dst + delta + kPitch * (rotation ^ 16u)};
  }

  unsigned octets, step, dst, rotation;
  unsigned picks[Levels > 1 ? Levels - 1 : 1];

  __device__ void place(const plan::CarryRoute& route, unsigned lead_mask, unsigned k,
                        unsigned leaf, unsigned rank, unsigned target) {
    octets = ops::warp_uniform(FoldTiles::octets(lead_mask + 1, route.split));
    step = lead_mask + 1;
    rotation = FoldTiles::rotation(k, octets);
    dst = ops::taken_here(target + 16 * FoldTiles::line(leaf, k, rank));
    leading = ops::taken_here(leading + (leaf & lead_mask) + rotation);
    //: Each outside line has two byte selectors, one octet bit per level
    //: and a shared pitch flag for eight or sixteen token rows.
    unsigned choices = 0;
    if constexpr (Pair && Levels > 2) choices = picks[0];
    static_for<Levels - 1>([&](auto i) {
      auto& src = other[i];
      src.base = ops::taken_here(src.base + ((leaf >> src.shift) & src.mask));
      if constexpr (Pair) {
        const auto select = src.selectors(ops::last_set(step));
        choices |= (select & 255) << (8 * i);
        choices |= ((src.base >> 3) & 1) << (24 + i);
      } else
        picks[i] = ops::taken_here(src.pair(src.base, step));
      src.base = ops::taken_here(src.base & (Pair ? ~7u : ~3u));
    });
    if constexpr (Pair && Levels > 1) {
      picks[0] = ops::taken_here(choices);
    }
  }

  //: Capture and publication use the same run-invariant octet count.
  //: A masked load supplies zero. An absent vector is never read.
  __device__ void capture(Captured& raw, bool live, unsigned offset = 0) const {
    static_for<Levels - 1>([&](auto i) {
      auto addr = other[i].base;
      if constexpr (Pair && i > 0) {
        const auto choices = ops::taken_here(picks[0]);
        const auto stride = 256u << ((choices >> 27) & 1);
        addr = (other[0].base & ~15u) + i * stride + ((choices >> (21 + i)) & 8);
      }
      if constexpr (Pair) {
        const auto v = ops::load_shared_u64_if(addr + offset, live);
        raw.digits[i] = ops::taken_here(ops::prmt(v.x, v.y, ops::taken_here(picks[0]) >> (8 * i)));
      } else {
        raw.digits[i] = ops::load_shared_u32_if(addr + offset, live);
      }
    });
    if (octets == 1) {
      raw.first = ops::load_shared_u64_if(leading + offset, live);
      raw.second = {};
    } else {
      const auto vector = ops::snapshot_shared_if(leading + offset, live);
      raw.first = {vector.x, vector.y};
      raw.second = {vector.z, vector.w};
    }
    if constexpr (kVectors > 1) {
      if (octets > 2) raw.more[0] = ops::snapshot_shared_if((leading ^ 16u) + offset, live);
    }
  }

  __device__ unsigned factor(const Captured& raw, unsigned tuple, unsigned leaf, float seed,
                             DigitPrefix<Levels>& prefix) const {
    const auto f = prefix.product(leaf, seed, [&](auto i) {
      const auto x = raw.digits[i];
      const auto pair = Pair ? x : ops::prmt(x, x, picks[i]);
      return static_cast<float>((pair >> (8 * tuple)) & 255);
    });
    return ops::pack_bf16x2(f, f);
  }

  //: The only repeated leading vector is a 16-leaf pair. Widen other
  //: octets at their store, after the pending value bank has been issued.
  //: @region fold_expansion
  template <bool Wait = false>
  __device__ void publish(const Captured& raw, unsigned n, float product, unsigned delta,
                          bool store, unsigned done = 0, unsigned phase = 0) const {
    DigitPrefix<Levels> prefix{};
    prefix.bind(other);
    unsigned f = factor(raw, 0, 0, product, prefix);
    const auto a = ByteOctet::exact(raw.first);
    const auto panel = panel_vectors(delta);
    const auto base = panel.first;
    const auto first = a.scale(f);
    //: The forward worker owns this wait. A scan has already waited
    //: on its shared value and coefficient slot in deposit().
    if constexpr (Wait) {
      ops::mbar_wait_suspended(done, phase);
      ops::after_tensor_handoff();
    }
    ops::store_shared_u128_if(base, first, store);
    if (octets > 1) {
      const auto b = ByteOctet::exact(raw.second);
      ops::store_shared_u128_if(base + kPitch * 8, b.scale(f), true);
      if constexpr (kVectors > 1) {
        if (octets > 2) {
          const auto v = raw.more[0];
          const unsigned next = panel.second;
          ops::store_shared_u128_if(next, ByteOctet::exact({v.x, v.y}).scale(f), true);
          ops::store_shared_u128_if(next + kPitch * 8, ByteOctet::exact({v.z, v.w}).scale(f), true);
        } else if (n > 2 * step) {
          f = factor(raw, 1, step, product, prefix);
          ops::store_shared_u128_if(base + kPitch * step, a.scale(f), true);
          ops::store_shared_u128_if(base + kPitch * (step + 8), b.scale(f), true);
        }
      }
    }
  }
};

}  // namespace fsla::carry
