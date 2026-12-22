// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A worker lane owns one leaf in each 128-row state slab (docs/guides/blackwell/carry.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "carry/blackwell/address.cuh"
#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/storage.cuh"
#include "common/atoms/tensor.cuh"
#include "common/state_page.cuh"
#include "common/static_for.cuh"

namespace fsla::carry::blackwell {

struct Decoded {
  int digits[4][8];
  float unit;
};

struct PackedGroup {
  uint4 high[4];
  uint2 low[4];
  int exponent;

  __device__ Decoded decode() const {
    Decoded ready;
    ready.unit = state_page::pow2(exponent);
    static_for<4>([&](auto i) {
      static_for<8>(
          [&](auto j) { ready.digits[i][j] = state_page::mantissa8(high[i], low[i], j); });
    });
    return ready;
  }
};

struct Record {
  state_page::Geometry layout;
  std::uint64_t page;
  unsigned row, begin;
  bool live;

  __device__ PackedGroup prefetch(const std::uint8_t* plane, unsigned group) const {
    const auto* p = plane + page;
    const unsigned channel = begin + group * state_page::kChannelGroup;
    const auto* hi = reinterpret_cast<const uint4*>(p + layout.hi(row) + channel * 2);
    const auto* lo = reinterpret_cast<const uint2*>(p + layout.lo(row) + channel);
    const auto* tail = p + layout.tail(row);
    const auto* exponents = reinterpret_cast<const std::int8_t*>(tail + state_page::kExpAt);
    PackedGroup next;
    next.exponent = exponents[channel / state_page::kChannelGroup];
    static_for<4>([&](auto i) {
      next.high[i] = hi[i];
      next.low[i] = lo[i];
    });
    return next;
  }

  __device__ void store(std::uint8_t* plane, ops::TensorAddress address, unsigned group) const {
    ops::TensorOctet values[4];
    static_for<4>([&](auto i) { values[i] = ops::read_tensor_octet(address + 8 * i); });
    auto* p = plane + page;
    const unsigned channel = begin + group * state_page::kChannelGroup;
    auto* hi = reinterpret_cast<uint4*>(p + layout.hi(row) + channel * 2);
    auto* lo = reinterpret_cast<uint2*>(p + layout.lo(row) + channel);
    auto* exponents = reinterpret_cast<std::int8_t*>(p + layout.tail(row) + state_page::kExpAt);
    ops::tensor_reads_done();

    float maximum[4]{};
    static_for<4>([&](auto i) {
      static_for<8>([&](auto j) { maximum[i] = fmaxf(maximum[i], fabsf(values[i].values[j])); });
    });
    const float peak = fmaxf(fmaxf(maximum[0], maximum[1]), fmaxf(maximum[2], maximum[3]));
    const int exponent = state_page::group_exponent(peak);
    ops::store_global_u8_if(exponents + channel / state_page::kChannelGroup, exponent, live);
    static_for<4>([&](auto i) {
      int digits[8];
      static_for<8>(
          [&](auto j) { digits[j] = state_page::mantissa(values[i].values[j], exponent); });
      ops::store_global_u128_if(hi + i, state_page::pack_hi8(digits), live);
      ops::store_global_u64_if(lo + i, state_page::pack_lo8(digits), live);
    });
  }
};

template <class Bt, int Depth, int Share>
struct State {
  using S = Storage<Bt, Depth, Share>;
  using Tiles = typename S::Tiles;
  using T = Tensor<Share>;
  const Arguments& args;
  Box<Depth> box;
  ops::TensorAddress base;
  unsigned first, volume;
  state_page::Geometry layout;
  std::uint64_t head_offset;

  __device__ static State open(const Arguments& args, unsigned block, unsigned base, int rank,
                               int lane) {
    const auto box = Box<Depth>::at(args.grid, *args.record, block);
    constexpr auto kGroup = state_page::kChannelGroup;
    static_assert(kGroup == plan::CarryLayout::kNarrow);
    const auto padded = (static_cast<unsigned>(args.channels) + kGroup - 1) & ~(kGroup - 1);
    const state_page::Geometry layout{Share == kGroup ? kGroup : padded};
    const auto head = static_cast<std::uint64_t>(box.head) * layout.atom();
    return {args,
            box,
            {base + (static_cast<unsigned>(rank) << 21)},
            static_cast<unsigned>(T::row(rank, lane)),
            1u << args.grid.volume,
            layout,
            head << (args.grid.total - 4)};
  }

  __device__ Record record(unsigned row) const {
    const unsigned leaf = box.in_head(args.grid, row);
    const auto page = static_cast<std::uint64_t>(leaf / state_page::kLeaves) * layout.atom();
    return {layout, page, leaf % state_page::kLeaves, box.slice * Share, row < volume};
  }

  __device__ void place(unsigned row) const {
    const auto leaf = box.target(row);
    Tiles::template get<Publication>()[row] =
        S::image(leaf.row, 0, box.skew(leaf.row)) | (leaf.reader << 16);
  }

  template <int Group>
  __device__ void install(const Decoded& held, ops::TensorAddress address) const {
    static_for<4>([&](auto i) {
      ops::TensorOctet octet;
      static_for<8>([&](auto j) { octet.values[j] = held.digits[i][j] * held.unit; });
      ops::write_tensor_octet(address + Group * 32 + 8 * i, octet);
    });
  }

  //: @region state_mass
  __device__ void initialize_rows(unsigned member) const {
    float masses[T::kSlabs]{};
    if (args.state_in && box.slice == 0) {
      static_for<T::kSlabs>([&](auto i) {
        const auto leaf = record(first + 128 * i);
        const auto* tail = args.state_in + head_offset + leaf.page + leaf.layout.tail(leaf.row);
        masses[i] = __uint_as_float(
            ops::load_global_u32_if(reinterpret_cast<const unsigned*>(tail + state_page::kMassAt),
                                    leaf.live && (i & 1) == member, 0));
      });
    }
    static_for<T::kSlabs>([&](auto i) {
      if (128 * i < volume && (i & 1) == member) {
        place(first + 128 * i);
        ops::TensorOctet mass{};
        mass.values[0] = masses[i];
        ops::write_tensor_octet(base + T::kN * i + Share, mass);
      }
    });
  }

  //: A rank's two members enter alternate slabs, the slabs each then captures: a member's capture
  //: reads only rows and publication entries its own entry wrote.
  //: @region state_entry
  __device__ void enter(unsigned member) const {
    initialize_rows(member);
    const unsigned start = member * 128;
    static_for<Share / 32>([&](auto group) {
      auto address = base + member * T::kN;
      if (args.state_in && start < volume && box.slice * Share + 32 * group < layout.dv) {
        auto held = record(start + first).prefetch(args.state_in + head_offset, group);
#pragma unroll 1
        for (unsigned slab = start + 256; slab < volume; slab += 256) {
          const unsigned row = slab + first;
          const auto next = record(row);
          const auto ready = held.decode();
          held = next.prefetch(args.state_in + head_offset, group);
          install<group>(ready, address);
          address = address + 2 * T::kN;
        }
        install<group>(held.decode(), address);
      } else {
#pragma unroll 1
        for (unsigned slab = start; slab < volume; slab += 256) {
          static_for<4>([&](auto i) { ops::write_tensor_octet(address + 32 * group + 8 * i, {}); });
          address = address + 2 * T::kN;
        }
      }
    });
    ops::tensor_writes_done();
    ops::before_tensor_handoff();
    ops::warp_sync();
  }

  //: A rank's two members take alternate slabs. A slab is captured once both octet groups are
  //: in registers, and its fold may then overwrite it.
  //: @region capture
  template <class Captured>
  __device__ void capture(unsigned member, Captured captured) const {
    const auto* offsets = Tiles::template get<Publication>();
    auto* image = Tiles::template get<Image>();
    ops::after_tensor_handoff();
    auto address = base + member * T::kN;
#pragma unroll 1
    for (unsigned slab = member * 128; slab < volume; slab += 256) {
      const unsigned row = slab + first;
      const auto group = [&](auto begin, auto count) {
        ops::TensorOctet batch[count];
        static_for<count>(
            [&](auto i) { batch[i] = ops::read_tensor_octet(address + (begin + i) * 8); });
        const auto target = offsets[row];
        const unsigned reader = row < volume ? target >> 16 : box.rank;
        const bool own = reader == box.rank;
        const auto line = target & 0xffffu;
        ops::tensor_reads_done();
        static_for<count>([&](auto i) {
          const auto& x = batch[i].values;
          const auto packed =
              make_uint4(ops::pack_bf16x2(x[0], x[1]), ops::pack_bf16x2(x[2], x[3]),
                         ops::pack_bf16x2(x[4], x[5]), ops::pack_bf16x2(x[6], x[7]));
          //: A row this CTA reads is stored here; a row a peer reads, into that peer's image.
          if (row < volume && own) image[line + 8 * (begin + i)] = packed;
          ops::store_peer_v4_if(
              ops::peer_addr(ops::smem_addr(image + line + 8 * (begin + i)), reader), packed,
              row < volume && !own);
        });
      };
      group(std::integral_constant<int, 0>{}, std::integral_constant<int, 5>{});
      if constexpr (Share == plan::CarryLayout::kWide)
        group(std::integral_constant<int, 5>{}, std::integral_constant<int, 4>{});
      ops::before_tensor_handoff();
      captured(slab / 128);
      address = address + 2 * T::kN;
    }
    ops::async_fence();
    ops::cluster_async_fence();
    ops::before_tensor_handoff();
  }

  //: @region state_exit
  __device__ void exit() const {
    auto* output = args.state_out;
    if (!output) return;
    output += head_offset;
    ops::after_tensor_handoff();
    auto address = base;
#pragma unroll 1
    for (unsigned slab = 0; slab < volume; slab += 128) {
      const unsigned row = slab + first;
      const auto mass = ops::read_tensor_octet(address + Share);
      const auto leaf = record(row);
      static_for<Share / 32>([&](auto group) {
        if (leaf.begin + group * 32 < leaf.layout.dv)
          leaf.store(output, address + group * 32, group);
      });
      auto* tail = output + leaf.page + leaf.layout.tail(leaf.row);
      ops::store_global_u32_if(tail + state_page::kMassAt, __float_as_uint(mass.values[0]),
                               box.slice == 0 && leaf.live);
      address = address + T::kN;
    }
    ops::before_tensor_handoff();
  }
};

}  // namespace fsla::carry::blackwell
