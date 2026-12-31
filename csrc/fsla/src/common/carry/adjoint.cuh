// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Signed mass occupies one tensor octet per deposit destination.
#pragma once

#include "carry/blackwell/state.cuh"
#include "common/carry/scan_inputs.cuh"

namespace fsla::carry::pullback {

struct SignedCell {
  unsigned leaf;
  bool live;

  //: At sixteen leaves each physical warp supplies only its low sixteen rows.
  __host__ __device__ static constexpr SignedCell at(unsigned n, unsigned banks, unsigned d,
                                                     unsigned rank, unsigned lane, unsigned bank,
                                                     unsigned half, unsigned volume) {
    const bool narrow = n <= 32;
    const unsigned row = rank * 32 + lane;
    const unsigned offset = n == 16   ? (rank % 2) * 8 + lane % 8
                            : n == 32 ? (row % 64 / 16) * 8 + lane % 8
                                      : row & (n - 1);
    const unsigned leaf = (d * banks + bank) * n + offset;
    return {leaf, leaf < volume && (n == plan::CarryBlock::kMaxFragment || bank / 2 == rank / 2)
                      && (n != 16 || lane < 16) && (!narrow || (lane / 8) % 2 == half)};
  }
};

//: The selector's two halves address independent token IDs even for paired ranks.
struct SignedSelector {
  static constexpr unsigned kBytes = 16 * 8 * sizeof(std::uint16_t);
  static constexpr unsigned kStage = 2 * kBytes;
  static constexpr unsigned kTeam = 2 * kStage;

  __host__ __device__ static constexpr unsigned pair(unsigned row) {
    return 2 * (row / 4) + row % 2;
  }

  __host__ __device__ static constexpr unsigned parity(unsigned row) {
    return ((row >> 1) ^ (row >> 3)) & 1;
  }

  __device__ static unsigned capture(const float* dd, unsigned start, unsigned rank, unsigned banks,
                                     FoldPacket packet) {
    const unsigned lane = ops::lane_index();
    const auto row = lane & 15;
    const auto half = lane >> 4;
    const auto index = pair(row);
    const auto ids = ops::lane_broadcast(packet.pair, 4 * index);
    const unsigned id = (ids >> (16 * half)) & 65535;
    const bool live =
        (rank < banks) & ((rank & 1) == parity(row)) & (2 * index + half < packet.count);
    const auto data = ops::load_global_u32_if(
        reinterpret_cast<const unsigned*>(dd) + start + (live ? id : 0), live, 0);
    return data;
  }

  __device__ static void publish(ops::SmemAddr base, unsigned rank, unsigned n, unsigned bits) {
    const auto lane = ops::lane_index();
    const auto other = ops::lane_xor(bits, 16);
    const auto pair_bits = ops::pack_bf16x2(__uint_as_float(bits), __uint_as_float(other));
    const unsigned step = lane / 16;
    const bool wide = n > plan::CarryBlock::kQuarter;
    const unsigned data = !wide ? pair_bits : (pair_bits & 65535) << (step * 16);
    ops::store_shared_u32_if(base + kBytes * step + 16 * (lane % 16) + 4 * rank, data,
                             wide | (step == 0));
  }
};

enum class Action { kInit, kSave, kRestore, kPublish, kExit };

template <int Depth, unsigned Share, class Image>
struct Adjoint {
  using Arena = blackwell::CarryPrefix;
  using Owner = blackwell::StateOwner<Share, Image>;
  using Shape = plan::CarryShapeLayout<Share>;
  static constexpr unsigned kBanks = Shape::kBanks;
  const ReverseInputs& args;
  const Owner& owner;
  Arena& arena;

  __device__ float* slot(unsigned leaf, unsigned channel) const {
    const auto& box = arena.traversal[0];
    unsigned base = 0;
    static_for<Depth>([&](auto i) {
      base |= ((box.origin >> (8 * i)) & 255) << ((args.storage_shift >> (8 * i)) & 255);
    });
    const unsigned pitch = args.writers.channels + 1;
    const auto offset = std::uint64_t{box.writer} * pitch << args.leaf_bits;
    const unsigned local = base | arena.mapping.template permute<Depth>(leaf, args.storage_shift);
    return args.adjoint + offset + std::uint64_t{local} * pitch + channel;
  }

  //: Channel rows have an odd FP32 pitch. Only scalar accesses are naturally aligned.
  template <bool Import>
  __device__ void channels() const {
    const unsigned channel =
        owner.slice * Share + 32 * (owner.rank / kBanks) + StateMap::channel(owner.lane);
    const unsigned n = arena.route.fragment;
    const unsigned bank = owner.rank % kBanks;
    const auto live = channel < args.writers.channels;

#pragma unroll 1
    for (unsigned d = owner.team; (kBanks * d + bank) * n < arena.route.volume;
         d += plan::CarryBlock::kSchedulers) {
      const auto start = (d * kBanks + bank) * n;
      const auto tensor = owner.base(arena.tensor) + d * n;
      const auto stride =
          std::uint64_t{arena.mapping.template permute<Depth>(1, args.storage_shift)}
          * (args.writers.channels + 1);
      const auto fetch = [&](unsigned j) {
        ops::TensorOctet data;
        const auto* input = slot(start + j, live ? channel : 0);
        static_for<8>([&](auto i) {
          data.values[i] = __uint_as_float(ops::load_global_u32_if(
              reinterpret_cast<const unsigned*>(input + i * stride), live, 0));
        });
        return data;
      };
      auto current = Import ? fetch(0) : ops::read_tensor_octet({tensor});
#pragma unroll 1
      for (unsigned j = 0; j < n; j += 8) {
        if constexpr (Import) {
          ops::write_tensor_octet({tensor + j}, current);
          if (j + 8 < n) current = fetch(j + 8);
        } else {
          ops::tensor_reads_done();
          const auto old = current;
          if (j + 8 < n) current = ops::read_tensor_octet({tensor + j + 8});
          auto* output = slot(start + j, live ? channel : 0);
          static_for<8>([&](auto i) {
            ops::store_global_u32_if(output + i * stride, __float_as_uint(old.values[i]), live);
          });
        }
      }
    }
    if constexpr (Import) ops::tensor_writes_done();
    ops::before_tensor_handoff();
  }

  template <Action Mode>
  __device__ void mass() const {
    constexpr bool writing = Mode == Action::kInit || Mode == Action::kRestore;
    if (owner.slice && Mode != Action::kPublish) return;
    const auto n = arena.route.fragment;
    const auto base = ops::smem_addr(&arena);
    const auto table = base + Image::kTable;
    const auto backup = base + arena.scan.backup;
    const bool distributed = ops::lane_all(arena.publication.group > 1);
    const auto first = owner.base(arena.tensor) + arena.scan.mass;

#pragma unroll 1
    for (unsigned d = owner.team; d < arena.scan.destinations; d += plan::CarryBlock::kSchedulers) {
      const auto at = first + 8 * d;
      ops::TensorOctet data{};
      if constexpr (!writing) {
        if (!owner.slice) {
          data = ops::read_tensor_octet({at});
          ops::tensor_reads_done();
        }
      }
      static_for<kBanks>([&](auto bank) {
        const auto cell =
            SignedCell::at(n, kBanks, d, owner.rank, owner.lane, bank, 0, arena.route.volume);
        const auto leaf = cell.live ? cell.leaf : 0u;
        if constexpr (Mode == Action::kInit) {
          if (args.adjoint)
            data.values[2 * bank] = __uint_as_float(ops::load_global_u32_if(
                reinterpret_cast<const unsigned*>(slot(leaf, args.writers.channels)), cell.live,
                0));
        } else if constexpr (Mode == Action::kSave || Mode == Action::kRestore) {
          static_for<2>([&](auto half) {
            const auto part = SignedCell::at(n, kBanks, d, owner.rank, owner.lane, bank, half,
                                             arena.route.volume);
            const auto ptr = backup + 8 * (part.live ? part.leaf : 0u) + 4 * half;
            if constexpr (Mode == Action::kSave)
              ops::store_shared_f32_if(ptr, data.values[2 * bank + half], part.live);
            else
              data.values[2 * bank + half] = ops::load_shared_f32_if(ptr, part.live);
          });
        } else {
          auto right = data.values[2 * bank + 1];
          if (ops::lane_all(n <= 32)) right = ops::lane_xor(right, 8);
          const auto bits = __float_as_uint(data.values[2 * bank] + right);
          if constexpr (Mode == Action::kExit) {
            ops::store_global_u32_if(slot(leaf, args.writers.channels), bits, cell.live);
          } else {
            const auto target = ops::load_shared_u32(table + Shape::kVolume * 8 + leaf * 4);
            Image::publish_mass(table, leaf, target, bits, distributed, cell.live);
          }
        }
      });
      if constexpr (writing) ops::write_tensor_octet({at}, data);
    }
    if constexpr (writing) ops::tensor_writes_done();
    if constexpr (Mode == Action::kPublish) ops::async_fence();
    ops::before_tensor_handoff();
  }
};
}  // namespace fsla::carry::pullback
