// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The same fold-coordinate transform serves state import, publication and export.
#pragma once

#include "carry/blackwell/schedule.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/tensor.cuh"

namespace fsla::carry::blackwell {

//: The selector MMA scatters the banks over rows and columns. The second partial
//: lives eight rows away on narrow fragments and four columns away on wide ones.
struct MassCell {
  unsigned leaf;
  bool owner;

  __host__ __device__ static constexpr unsigned selector(unsigned step) {
    return step / 2 + 2 * (step % 2);
  }

  __host__ __device__ static constexpr MassCell at(unsigned n, unsigned team, unsigned rank,
                                                   unsigned lane, unsigned col) {
    const unsigned row = 32 * rank + lane;
    const unsigned k = n == 16   ? (lane & 7) + 8 * (rank & 1)
                       : n == 32 ? (lane & 7) + 8 * ((row % 64) / 16)
                                 : row % 64;
    const unsigned bank = 4 * (team + 4 * (col / 2)) + 2 * (rank / 2) + col % 2;
    const bool keep = n == 16 ? lane < 8 : n == 32 ? !(lane & 8) : true;
    return n == Layout::kMaxFragment ? MassCell{(4 * team + col) * n + row, col < 4}
                                     : MassCell{bank * n + k, keep};
  }
};

//: MN-major 64-byte swizzle in 16-byte lines. Four adjacent tiles share the last
//: channel octet. The leading offset stays fixed over a 256-leaf segment.
struct ReadImage {
  static constexpr unsigned kValueLines = Layout::kVolume * 4;
  static constexpr unsigned kTable = Layout::kPrefixBytes + Layout::kImageBytes;
  static constexpr unsigned kMassTable = kTable + sizeof(uint2) * Layout::kVolume;
  static_assert(kMassTable + sizeof(unsigned) * Layout::kVolume == FoldTiles::kSelectors);

  __host__ __device__ static constexpr unsigned value(unsigned y) { return 4 * y + ((y >> 1) & 3); }

  __host__ __device__ static constexpr unsigned mass(unsigned y, unsigned bits) {
    const auto tile = y >> bits;
    const auto row = ((tile >> 2) << bits) + (y & ((1u << bits) - 1));
    return kValueLines + 4 * row + ((tile ^ (y >> 1)) & 3);
  }

  __host__ __device__ static constexpr unsigned leading(unsigned tile, unsigned width) {
    return kValueLines + (tile & 3) - 4 * width * (tile - (tile >> 2));
  }

  template <int Levels>
  __device__ static void bind(CarryPrefix& arena, const StateMap& map, unsigned rank, unsigned x,
                              unsigned bits) {
    const auto slot = map.target<Levels>(x, rank);
    const auto base = ops::smem_addr(&arena);
    const auto image = base + Layout::kPrefixBytes;
    unsigned v = image + 16 * value(slot.leaf), m = image + 16 * mass(slot.leaf, bits);
    unsigned ready = 0;
    if (arena.publication.group > 1) {
      const auto peer = arena.publication.first_peer + slot.peer;
      v = ops::peer_addr(v, peer);
      m = ops::peer_addr(m, peer);
      ready = ops::peer_addr(ops::smem_addr(&arena.publication.image.ready), peer);
    }
    ops::store_shared_u32(base + kTable + 8 * x, v);
    ops::store_shared_u32(base + kTable + 8 * x + 4, ready);
    ops::store_shared_u32(base + kMassTable + 4 * x, m);
  }
};

struct MassLane {
  unsigned owner, slot;

  __host__ __device__ constexpr float select(float a, float b, float c, float d) const {
    return slot >= 2 ? (slot == 3 ? d : c) : (slot == 1 ? b : a);
  }

  __host__ __device__ static constexpr MassLane at(unsigned n, unsigned lane) {
    return {n == 16   ? lane & 7
            : n == 32 ? (lane & 7) + 2 * (lane & 8)
                      : lane,
            n == 16   ? lane >> 3
            : n == 32 ? lane >> 4
                      : 0u};
  }
};

struct StateOwner {
  unsigned team, rank, lane, slice;

  __device__ unsigned base(unsigned tensor) const { return tensor + (rank << 21); }

  __device__ unsigned mass(unsigned tensor) const {
    return base(tensor) + FoldTiles::mass_column(team);
  }

  //: Each rank saves two contiguous vectors per lane outside its read landing.
  __device__ ops::SmemAddr backup(CarryPrefix& arena, const plan::CarryRoute& route) const {
    const unsigned row = rank * ops::kBallotLanes + lane;
    return ops::smem_addr(&arena) + route.base(team) + route.read_pitch + sizeof(uint4) * row;
  }

  static constexpr unsigned kHalf = Layout::kMassBytes / 2;

  __device__ void restore_mass(CarryPrefix& arena, const plan::CarryRoute& route) const {
    if (slice || !route.saves_mass(team)) return;
    const auto src = backup(arena, route);
    const auto lo = ops::load_shared_v4(src);
    const auto hi = ops::load_shared_v4(src + kHalf);
    const ops::TensorWords8 bits{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    ops::write_tensor_words({mass(arena.tensor)}, bits);
    ops::tensor_writes_done();
  }

  __device__ ops::TensorOctet capture_mass(unsigned tensor, unsigned n,
                                           ops::SmemAddr save = 0) const {
    ops::TensorOctet m{};
    if (!slice) {
      m = ops::read_tensor_octet({mass(tensor)});
      ops::tensor_reads_done();
      if (save) {
        static_for<2>([&](auto i) {
          const auto* v = m.values + 4 * i;
          const auto words = make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]),
                                        __float_as_uint(v[2]), __float_as_uint(v[3]));
          ops::store_shared_u128_if(save + i * kHalf, words, true);
        });
      }
      if (n <= 32) {
        static_for<8>([&](auto j) { m.values[j] += ops::lane_xor(m.values[j], 8); });
      } else {
        static_for<4>([&](auto j) { m.values[j] += m.values[j + 4]; });
      }
    }
    return m;
  }

  __device__ void publish_mass(unsigned table, unsigned x, unsigned value, unsigned volume,
                               bool distributed) const {
    const auto index = x & (Layout::kVolume - 1);
    const auto addr =
        ops::load_shared_u32_if(table + sizeof(uint2) * Layout::kVolume + index * 4, true);
    const auto data = make_uint4(value, 0, 0, 0);
    if (distributed) {
      const auto ready = ops::load_shared_u32_if(table + index * 8 + 4, true);
      ops::send_peer_vector(addr, data, ready);
    } else
      ops::store_shared_u128_if(addr, data, x < volume);
  }

  //: @region image_publication
  __device__ void publish(CarryPrefix& arena, plan::CarryRoute route) const {
    const bool distributed = ops::lane_all(arena.publication.group > 1);
    const unsigned n = route.fragment;
    const auto table = ops::smem_addr(&arena) + ReadImage::kTable;
    const auto get = [&](unsigned x) { return ops::load_shared_u64_if(table + x * 8, true); };
    const auto ch = StateMap::channel(lane);
    const auto selector = lane & 1 ? 0x3276u : 0x5410u;
    const auto mask = (ch & 30u) * 2;
#pragma unroll 1
    for (unsigned d = team; (4 * d + rank) * n < route.volume; d += Layout::kSchedulers) {
      const auto start = base(arena.tensor) + d * n;
      auto pending = ops::read_tensor_run({start});
#pragma unroll 1
      for (unsigned j = 0; j < n; j += 16) {
        const unsigned x = (4 * d + rank) * n + j;

        uint2 ref[8];
        static_for<8>([&](auto i) { ref[i] = get(x + 2 * i + (lane & 1)); });
        ops::tensor_reads_done();
        unsigned packed[8];
        static_for<8>([&](auto i) {
          packed[i] = ops::pack_bf16x2(pending.values[2 * i], pending.values[2 * i + 1]);
        });
        if (j + 16 < n) pending = ops::read_tensor_run({start + j + 16});
        static_for<8>([&](auto i) {
          const auto pair = packed[i];
          packed[i] = ops::prmt(pair, ops::lane_xor(pair, 1), selector);
        });
        if (distributed) {
          static_for<8>([&](auto i) { ops::send_peer_word(ref[i].x ^ mask, packed[i], ref[i].y); });
        } else {
          static_for<8>([&](auto i) { ops::store_shared_u32(ref[i].x ^ mask, packed[i]); });
        }
      }
    }
    const auto save = route.saves_mass(team) ? backup(arena, route) : 0;
    auto m = capture_mass(arena.tensor, n, save);
    const auto source = MassLane::at(n, lane);
    const auto owner = source.owner;
    const bool compact = ops::lane_all(n < 64);
    if (n < Layout::kMaxFragment || team < 2) {
      static_for<2>([&](auto q) {
        float value = m.values[q];
        if (compact) {
          float a = ops::lane_broadcast(m.values[q], owner),
                b = ops::lane_broadcast(m.values[q + 2], owner);
          float c = ops::lane_broadcast(m.values[q + 4], owner),
                e = ops::lane_broadcast(m.values[q + 6], owner);
          value = source.select(a, b, c, e);
        }
        const auto x = MassCell::at(n, team, rank, owner, 2 * source.slot + q).leaf;
        publish_mass(table, x, ops::pack_bf16x2(value, 0.f), route.volume, distributed);
      });
      if (n == Layout::kMaxFragment) {
        static_for<2>([&](auto q) {
          const auto x = MassCell::at(n, team, rank, lane, q + 2).leaf;
          publish_mass(table, x, ops::pack_bf16x2(m.values[q + 2], 0.f), route.volume, distributed);
        });
      }
    }
    ops::async_fence();
    ops::before_tensor_handoff();
  }
};
}  // namespace fsla::carry::blackwell
