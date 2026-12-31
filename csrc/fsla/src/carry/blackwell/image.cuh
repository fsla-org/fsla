// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The same fold-coordinate transform serves state import, publication and export.
#pragma once

#include "carry/blackwell/schedule.cuh"
#include "common/carry/fold_tiles.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/tensor.cuh"

namespace fsla::carry::blackwell {

//: A row occupies one swizzle line. Consecutive segments share the
//: extra mass octet. The descriptor stride is constant within a segment.
template <unsigned Share>
struct ReadImage {
  using Shape = plan::CarryShapeLayout<Share>;
  static constexpr unsigned kLines = Share / 8;
  static constexpr unsigned kValueLines = Shape::kVolume * kLines;
  static constexpr unsigned kTable = Layout::kPrefixBytes + Shape::kImageBytes;
  static constexpr unsigned kMassTable = kTable + sizeof(uint2) * Shape::kVolume;
  static_assert(kMassTable + sizeof(unsigned) * Shape::kVolume <= FoldTiles::kSelectors);

  __host__ __device__ static constexpr unsigned swizzle(unsigned y) {
    return ((y * kLines) >> 3) & (kLines - 1);
  }

  __host__ __device__ static constexpr unsigned value(unsigned y) {
    return kLines * y + swizzle(y);
  }

  __host__ __device__ static constexpr unsigned mass(unsigned y, unsigned bits) {
    const auto tile = y >> bits;
    const auto row = ((tile / kLines) << bits) + (y & ((1u << bits) - 1));
    return kValueLines + kLines * row + ((tile ^ swizzle(row)) & (kLines - 1));
  }

  __host__ __device__ static constexpr unsigned leading(unsigned tile, unsigned width) {
    return kValueLines + tile % kLines - kLines * width * (tile - tile / kLines);
  }

  __host__ __device__ static constexpr unsigned seed(unsigned part, unsigned segment) {
    return kLines * part * segment | (leading(part, segment) << 16);
  }

  //: A stripe crosses a segment only at full segment width. The mass line
  //: then advances by one while the value plane advances by kVolume lines.
  __host__ __device__ static constexpr unsigned advance(unsigned descriptor, unsigned next,
                                                        unsigned leaves) {
    const auto wrap = (next & (Shape::kSegment - 1)) == 0;
    return descriptor + leaves * kLines + (wrap ? (1u - Shape::kVolume) << 16 : 0);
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

template <unsigned Share, class Image = ReadImage<Share>>
struct StateOwner {
  using Shape = plan::CarryShapeLayout<Share>;
  static constexpr unsigned kBanks = Shape::kBanks;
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
    if (Shape::kParts > 1 || slice || !route.saves_mass(team)) return;
    const auto src = backup(arena, route);
    const auto lo = ops::load_shared_v4(src);
    const auto hi = ops::load_shared_v4(src + kHalf);
    const ops::TensorWords8 bits{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    ops::write_tensor_words({mass(arena.tensor)}, bits);
    ops::tensor_writes_done();
  }

  //: The last sequential read partial reuses columns 480..487. Save
  //: the new, unrounded state after fold, never the preceding image.
  __device__ void save_mass(CarryPrefix& arena, const plan::CarryRoute& route) const {
    if (slice || !route.saves_mass(team)) return;
    const auto bits = ops::read_tensor_octet({mass(arena.tensor)});
    const auto dst = backup(arena, route);
    ops::tensor_reads_done();
    static_for<2>([&](auto j) {
      const auto* v = bits.values + 4 * j;
      ops::store_shared_u128_if(dst + j * kHalf,
                                make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]),
                                           __float_as_uint(v[2]), __float_as_uint(v[3])),
                                true);
    });
    ops::before_tensor_handoff();
  }

  __device__ ops::TensorOctet capture_mass(unsigned tensor, unsigned n) const {
    ops::TensorOctet m{};
    if (!slice) {
      m = ops::read_tensor_octet({mass(tensor)});
      ops::tensor_reads_done();
      if (n <= 32) {
        static_for<8>([&](auto j) { m.values[j] += ops::lane_xor(m.values[j], 8); });
      } else {
        static_for<4>([&](auto j) { m.values[j] += m.values[j + 4]; });
      }
    }
    return m;
  }

  __device__ void publish_mass(unsigned table, unsigned x, unsigned value, bool distributed,
                               bool live) const {
    const auto index = live ? x : 0u;
    const auto addr =
        ops::load_shared_u32_if(table + sizeof(uint2) * Shape::kVolume + index * 4, true);
    if constexpr (!std::is_same_v<Image, ReadImage<Share>>) {
      Image::publish_mass(table, index, addr, value << 16, distributed, live);
      return;
    }
    const auto data = make_uint4(value, 0, 0, 0);
    if (distributed) {
      const auto ready = ops::load_shared_u32_if(table + index * 8 + 4, true);
      ops::send_peer_vector(addr, data, ready, live);
    } else
      ops::store_shared_u128_if(addr, data, live);
  }

  //: @region image_publication
  __device__ void publish_values(CarryPrefix& arena, plan::CarryRoute route) const {
    const bool distributed = ops::lane_all(arena.publication.group > 1);
    const unsigned n = route.fragment;
    const auto table = ops::smem_addr(&arena) + Image::kTable;

    const auto get = [&](unsigned x) { return ops::load_shared_u64_if(table + x * 8, true); };
    const auto ch = StateMap::channel(lane) + 32 * (rank / kBanks);
    const auto selector = lane & 1 ? 0x3276u : 0x5410u;
    const auto mask = (ch & 62u) * 2;
    const unsigned bank = rank % kBanks;
    const auto range = PublicationRange::of(n, team);
#pragma unroll 1
    for (unsigned d = range.first; (kBanks * d + bank) * n < route.volume;
         d += Layout::kSchedulers) {
      const auto start = base(arena.tensor) + d * n + range.offset;
      const auto load = [&](unsigned j) { return ops::read_tensor_octet({start + j}); };
      constexpr unsigned step = 8;
      auto pending = load(0);
#pragma unroll 1
      for (unsigned j = 0; j < range.count; j += step) {
        const unsigned x = (kBanks * d + bank) * n + range.offset + j;
        uint2 ref[4];
        static_for<4>([&](auto i) { ref[i] = get(x + 2 * i + (lane & 1)); });
        ops::tensor_reads_done();
        unsigned packed[4];
        static_for<4>([&](auto i) {
          packed[i] = ops::pack_bf16x2(pending.values[2 * i], pending.values[2 * i + 1]);
        });
        if (j + step < range.count) pending = load(j + step);
        static_for<4>([&](auto i) {
          const auto pair = packed[i];
          packed[i] = ops::prmt(pair, ops::lane_xor(pair, 1), selector);
        });
        if (distributed) {
          static_for<4>([&](auto i) { ops::send_peer_word(ref[i].x ^ mask, packed[i], ref[i].y); });
        } else {
          static_for<4>([&](auto i) { ops::store_shared_u32(ref[i].x ^ mask, packed[i]); });
        }
      }
    }
  }

  __device__ void publish(CarryPrefix& arena, plan::CarryRoute route) const {
    publish_values(arena, route);
    const bool distributed = ops::lane_all(arena.publication.group > 1);
    const unsigned n = route.fragment;
    const auto table = ops::smem_addr(&arena) + Image::kTable;
    const auto m = capture_mass(arena.tensor, n);
    //: At N128 the row is the leaf offset and each bank owns a column.
    //: Smaller fragments use the packed selector rows and two output columns.
    const bool widest = ops::warp_uniform(n) == Layout::kMaxFragment;
    if (Share == plan::CarryLayout::kWide && widest) {
      static_for<kBanks>([&](auto i) {
        const auto x = MassCell::at(n, team, rank, lane, i, kBanks).leaf;
        publish_mass(table, x, ops::pack_bf16x2(m.values[i], 0.f), distributed, x < route.volume);
      });
    } else if (ops::lane_all(rank < kBanks)) {
      const auto source = MassLane::at(n, lane);
      const auto owner = source.owner;
      const bool compact = ops::lane_all(n < 64);
      static_for<2>([&](auto q) {
        float value = m.values[q];
        if (compact) {
          float a = ops::lane_broadcast(m.values[q], owner),
                b = ops::lane_broadcast(m.values[q + 2], owner);
          float c = ops::lane_broadcast(m.values[q + 4], owner),
                e = ops::lane_broadcast(m.values[q + 6], owner);
          value = source.select(a, b, c, e);
        }
        const auto x = MassCell::at(n, team, rank, owner, 2 * source.slot + q, kBanks).leaf;
        publish_mass(table, x, ops::pack_bf16x2(value, 0.f), distributed, x < route.volume);
      });
    }
    ops::async_fence();
    ops::before_tensor_handoff();
  }
};
}  // namespace fsla::carry::blackwell
