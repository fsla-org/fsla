// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// State traffic is confined to the two ends of a call.
#pragma once

#include "carry/blackwell/image.cuh"
#include "common/state_page.cuh"

namespace fsla::carry::blackwell {

struct StatePlane {
  state_page::Geometry page;
  std::uint64_t first;
  unsigned strides;

  template <int Levels>
  __device__ static StatePlane of(const ScheduleInputs& args, const MaskBox& box) {
    unsigned origin = 0;
    static_for<Levels>([&](auto i) {
      origin |= ((box.origin >> (8 * i)) & 255) << ((args.storage_shift >> (8 * i)) & 255);
    });
    return {{(args.writers.channels + 31) & ~31u},
            (std::uint64_t(box.writer) << args.leaf_bits) + origin,
            args.storage_shift};
  }

  __device__ std::uint64_t atom(unsigned leaf) const {
    return ((first + leaf) / state_page::kLeaves) * page.atom();
  }

  //: Each CTA owns its own exponent byte even when entry and exit alias.
  struct Parts {
    int hi, lo, exponent;

    __device__ float value() const {
      return static_cast<float>(256 * hi + lo) * state_page::pow2(exponent);
    }
  };

  __device__ Parts load(const unsigned char* input, unsigned leaf, unsigned channel) const {
    const auto* data = input + atom(leaf);
    const unsigned row = (first + leaf) % state_page::kLeaves;
    const auto hi = reinterpret_cast<const std::int16_t*>(data + page.hi(row))[channel];
    const unsigned lo = data[page.lo(row) + channel];
    const int e =
        static_cast<signed char>(data[page.tail(row) + state_page::kExpAt + channel / 32]);
    return {hi, int(lo), e};
  }

  __device__ void store(unsigned char* output, unsigned leaf, unsigned channel, int m, int e,
                        bool live) const {
    auto* data = output + atom(leaf);
    const unsigned row = (first + leaf) % state_page::kLeaves;
    ops::store_global_u16_if(data + page.hi(row) + 2 * channel, m >> 8, live);
    ops::store_global_u8_if(data + page.lo(row) + channel, m, live);
    auto* exponents = data + page.tail(row) + state_page::kExpAt;
    ops::store_global_u8_if(exponents + channel / 32, e, live & !(channel & 31));
    static_for<3>([&](auto i) {
      ops::store_global_u8_if(exponents + i + 1, 0, live & (!channel) & ((i + 1) * 32 >= page.dv));
    });
  }

  template <bool Import, int Levels, unsigned Share>
  __device__ void transfer(const ScheduleInputs& args, const StateOwner<Share>& owner,
                           const StateMap& map, CarryPrefix& arena) const {
    const auto tensor = arena.tensor;
    const auto& shape = arena.route;
    const unsigned n = shape.fragment;
    constexpr auto banks = plan::CarryShapeLayout<Share>::kBanks;
    const unsigned bank = owner.rank % banks;
    const unsigned channel =
        Share * owner.slice + 32 * (owner.rank / banks) + StateMap::channel(owner.lane);
    const auto physical = [&](unsigned x) { return map.permute<Levels>(x, strides); };
    const unsigned step = physical(1);
    const bool present = ops::lane_all(channel < page.dv);
    constexpr unsigned cols = Import ? 8 : 4;
#pragma unroll 1
    for (unsigned d = owner.team; (banks * d + bank) * n < shape.volume; d += Layout::kSchedulers) {
      if (!present) break;
      const auto base = owner.base(tensor) + d * n;
      const unsigned start = (banks * d + bank) * n;

      struct Group {
        Parts row[8];
      };

      const auto fetch = [&](unsigned j) {
        Group g{};
        const unsigned x = physical(start + j);
        static_for<8>([&](auto k) { g.row[k] = load(args.entry, x + k * step, channel); });
        return g;
      };
      const auto capture = [&](unsigned j) { return ops::read_tensor_quartet({base + j}); };
      Group current{};
      std::conditional_t<Import, ops::TensorOctet, ops::TensorQuartet> values{};
      if constexpr (Import)
        current = fetch(0);
      else
        values = capture(0);
#pragma unroll 1
      for (unsigned j = 0; j < n; j += cols) {
        if constexpr (Import) {
          static_for<8>([&](auto k) { values.values[k] = current.row[k].value(); });
          ops::write_tensor_octet({base + j}, values);
          if (j + cols < n) current = fetch(j + cols);
        } else {
          ops::tensor_reads_done();
          unsigned peaks[cols];
          static_for<cols>([&](auto k) { peaks[k] = __float_as_uint(fabsf(values.values[k])); });
          static_for<cols>([&](auto k) { peaks[k] = ops::lane_max(peaks[k]); });
          int m[cols], e[cols];
          static_for<cols>([&](auto k) {
            e[k] = state_page::group_exponent(__uint_as_float(peaks[k]));
            m[k] = state_page::mantissa(values.values[k], e[k]);
          });
          const unsigned x = physical(start + j);
          values = j + cols < n ? capture(j + cols) : ops::TensorQuartet{};
          static_for<cols>(
              [&](auto k) { store(args.exit, x + k * step, channel, m[k], e[k], true); });
        }
      }
    }
    if (!owner.slice) {
      ops::TensorOctet mass{};
      if constexpr (!Import) mass = owner.capture_mass(tensor, n);
      const auto field = [&](unsigned i, unsigned data) {
        const auto cell = MassCell::at(n, owner.team, owner.rank, owner.lane, i, banks);
        const bool live = (i < 8) & cell.owner & (cell.leaf < shape.volume);
        const unsigned leaf = physical(cell.leaf);
        const auto offset =
            atom(leaf) + page.tail((first + leaf) % state_page::kLeaves) + state_page::kMassAt;
        if constexpr (Import)
          return ops::load_global_u32_if(reinterpret_cast<const unsigned*>(args.entry + offset),
                                         live, 0);
        else
          ops::store_global_u32_if(args.exit + offset, data, live);
        return 0u;
      };
      unsigned pending = 0;
      if constexpr (Import) pending = field(0, 0);
      //: Stream the columns in order. Avoid eight copies of the page address calculation.
#pragma unroll 1
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned next = pending;
        if constexpr (Import) {
          pending = field(i + 1, 0);
        } else
          field(i, __float_as_uint(mass.values[0]));
        static_for<7>([&](auto j) { mass.values[j] = mass.values[j + 1]; });
        mass.values[7] = __uint_as_float(next);
      }
      if constexpr (Import) ops::write_tensor_octet({owner.mass(tensor)}, mass);
    }
    if constexpr (Import) ops::tensor_writes_done();
    ops::before_tensor_handoff();
  }
};
}  // namespace fsla::carry::blackwell
