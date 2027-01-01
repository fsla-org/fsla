// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The channel contraction and its gradient consumers use the shared team stream.
#pragma once

#include "common/carry/scan_gradient.cuh"
#include "common/carry/scan_image.cuh"
#include "common/carry/read_worker.cuh"

namespace fsla::carry::pullback {

template <int Depth, unsigned Share, bool Reverse, class Service>
struct Contraction {
  using Image = EntryImage<Share>;
  using Layout = plan::CarryBlock;
  using ReadDrain = carry::blackwell::ReadDrain;
  static constexpr unsigned kRows = ops::kBallotLanes;
  static constexpr unsigned kRanks = Layout::kStreamWarps;
  static constexpr unsigned kLines = Share / 8;
  Service& service;
  const std::conditional_t<Reverse, ReverseInputs, Inputs>& args = service.args;
  carry::blackwell::CarryPrefix& arena = service.arena;
  unsigned team = service.team, rank = service.rank, slice = service.slice;
  bool issuer = service.issuer;
  unsigned& stripe = service.stripe;

  //: Eight adjacent channels per lane. Shuffle the token ID before changing
  //: ownership. An inactive row still supplies a zero vector to its MMA.
  __device__ void stage(ReadRows rows, unsigned token, ops::SmemAddr slab) const {
    const auto lane = ops::lane_index();
    constexpr unsigned kRowsPerLoad = kRows / kLines;
    const auto channels = args.writers.channels;
    const unsigned channel = (lane % kLines) * 8 + slice * Share;
    const unsigned row = lane / kLines;
    const unsigned group = rank * kRows;

    struct Load {
      uint4 a, b;
    };

    const auto fetch = [&](unsigned y) {
      const unsigned id = ops::lane_broadcast(token, y);
      const bool valid = (y < rows.count) & (channel < channels);
      if constexpr (Reverse) {
        const auto* base =
            args.writers.values + std::uint64_t{id} * channels + (valid ? channel : 0u);
        return Load{ops::load_global_vector_if(base, valid), {}};
      }
      const auto* base = args.dn + (std::uint64_t{id} * channels) + (valid ? channel : 0u);
      const auto a = ops::load_global_vector_if(base, valid);
      const auto b = ops::load_global_vector_if(base + 4, valid);
      return Load{a, b};
    };
    auto held = fetch(row);
    const auto store = [&](unsigned y, const Load& pair) {
      const auto& a = pair.a;
      const auto& b = pair.b;
      const auto data =
          Reverse ? a
                  : make_uint4(ops::pack_bf16x2(__uint_as_float(a.x), __uint_as_float(a.y)),
                               ops::pack_bf16x2(__uint_as_float(a.z), __uint_as_float(a.w)),
                               ops::pack_bf16x2(__uint_as_float(b.x), __uint_as_float(b.y)),
                               ops::pack_bf16x2(__uint_as_float(b.z), __uint_as_float(b.w)));

      const unsigned line = Image::Base::value(group + y) ^ (lane % kLines);
      ops::store_shared_u128_if(slab + 16 * line, data, true);
    };
#pragma unroll 1
    for (unsigned i = kRowsPerLoad; i < kRows; i += kRowsPerLoad) {
      const auto prior = held;
      held = fetch(row + i);
      store(row + i - kRowsPerLoad, prior);
    }
    store(row + kRows - kRowsPerLoad, held);
    ops::async_fence();
  }

  __device__ void issue(unsigned z, unsigned first, unsigned count, const PhaseRecord& phase,
                        unsigned previous, bool add, bool start, bool last) const {
    const bool elected = ops::lane_all(phase.control.z == kRanks - 1);
    const auto& result = arena.readers[team].result;
    if (start && elected) resource::Credit::reserve(ops::smem_addr(&result.free), stripe & 1);
    if (service.operands_ready(elected, 1 + 2 * team + !start, (start ? 2 : 1) * kRows * kRanks)) {
      const auto a = ops::MatrixDescriptor::local_line(phase.control.x);
      const auto b = ops::MatrixDescriptor::local_line(ops::smem_addr(&arena) + Image::kImage)
                     + first * kLines;
      if constexpr (Reverse) {
        if (previous != 0) {
          const auto input = phase.address.w + phase.control.w;
          const auto line =
              ops::MatrixDescriptor::local_line(ops::smem_addr(&arena) + Image::kImage)
              + (previous - 16) * kLines;
          const auto image = ops::MatrixDescriptor::mn<2 * Share>(line, 0, Share);
          const auto op = ops::TensorInstruction::bf16<Share>(kRanks * kRows);
          ops::tensor_mma<0>({input + 8}, {input}, image, op, {}, add, issuer, 1);
        }
      }
      if (!Reverse || count) {
        const auto step = ops::TensorInstruction::bf16_shared(count, kRanks * kRows);
        static_for<Share / 16>([&](auto k) {
          ops::tensor_mma_shared({z}, ops::MatrixDescriptor::k_panel<2 * Share>(a + 2 * k),
                                 ops::MatrixDescriptor::k_panel<2 * Share>(b + 2 * k), step, k != 0,
                                 issuer);
        });
      }
      ops::commit_tensor(phase.control.y, issuer);
      if (last) ops::commit_tensor(ops::smem_addr(&result.ready), issuer);
    }
  }

  //: Each raw generation belongs to a single live rank and rectangle. The four
  //: rows of a gather keep their relative displacement throughout the list.
  __device__ void digits(ReadRows rows, unsigned origin, unsigned digits, unsigned tile,
                         const PhaseRecord& phase) {
    if constexpr (Depth == 1 && !Reverse) return;
    if (!rows.count) return;
    const auto lane = ops::lane_index();
    if (!rows.implicit)
      ops::store_shared_u32_if(phase.address.y + 4 * lane,
                               PacketRows::coordinate(origin, rows.id, lane < rows.count), true);
    DigitTransfer<Depth> transfer{};
    transfer.group_bytes = 64 * Depth;
    transfer.leading_stride = DigitTransfer<Depth>::group_stride(16);
    const auto table = ops::smem_addr(arena.layouts[1].axes);
    static_for<Depth>([&](auto j) {
      const auto axis = ops::load_shared_u32(table + 4 * j);
      const auto map = ((axis >> 11) & 31) + unsigned(rows.implicit) * DigitMaps::kWidths;
      transfer.handle[j] = args.readers.slots + map;
      transfer.raw[j] = phase.address.x + 32 * kRows * j;
    });
    const auto n = ops::warp_uniform(arena.scan.rectangles);
#pragma unroll 1
    for (unsigned i = 0; i < n; ++i) {
      const auto x = i ? ops::load_shared_u32(ops::smem_addr(arena.bands + tile * n + i)) : digits;
      const auto at = make_uint4(x & 240u, (x >> 8) & 240u, (x >> 16) & 240u, (x >> 24) & 240u);
      service.send(transfer, at, rows, origin, phase, arena.route.read_pitch / kRanks);
    }
  }

  //: V supplies a complete swizzled slab. The final tensor commit completes
  //: the last read of this slab and, in reverse, the value gradient.
  __device__ void values(ReadRows rows, unsigned token, const PhaseRecord& phase) {
    const auto value_row =
        Reverse ? arena.value_origin
                      + (token - arena.traversal[1].writer * args.tokens) * args.writers.heads
                : token;
    stage(rows, value_row, phase.control.x);
    service.operands_ready(false, 1 + 2 * team, 2 * kRows * kRanks);
    const auto& result = arena.readers[team].result;
    resource::Credit::acquire(ops::smem_addr(&result.ready), stripe & 1);
    ops::after_tensor_handoff();
    const auto lane = ops::lane_index();
    const auto release = ops::smem_addr(&result.free);
    if constexpr (Reverse) {
      const auto first = slice * Share;
      const auto channels = args.writers.channels;
      const ReadDrain::Binding dst{args.d_values + first + ReadDrain::column(0, lane),
                                   nullptr,
                                   nullptr,
                                   first,
                                   channels,
                                   phase.address.w + phase.control.w + 8 + (rank << 21),
                                   release,
                                   ReadDrain::vectors(first, channels, Share)};
      ReadDrain::run<Share, false>(dst, lane, rows, value_row, 1.0f);
    } else {
      resource::Credit::release(release, lane == 0);
    }
    ++stripe;
  }

  __device__ void differentiate(const ReadRun& run, unsigned term, unsigned digits, unsigned token,
                                unsigned source, ReadRows rows, const PhaseRecord& phase,
                                unsigned version, bool& wait_image) {
    const auto lane = ops::lane_index();
    const bool live = lane < rows.count;
    const bool active = ops::lane_any(live);
    const bool implicit = rows.implicit;
    const auto z = phase.address.w;
    const auto& box = arena.traversal[1];
    const auto rectangles = ops::warp_uniform(arena.scan.rectangles);
    const auto height = ops::warp_uniform(arena.scan.height);
    const auto steps = Reverse ? 16u : min(phase.control.w, height * 16);
    const auto scalar =
        Reverse ? __float_as_uint(float(slice == 0))
                : ops::load_global_u32_if(reinterpret_cast<const unsigned*>(args.dd) + token,
                                          live & (slice == 0), 0);
    float weights[Depth];
    if constexpr (Depth > 1 || Reverse) {
      static_for<Depth>([&](auto j) {
        const auto axis = box.axis(j);
        const auto* in = (Reverse ? args.write_scale[axis] : args.read_scale[axis]) + source;
        weights[j] = __uint_as_float(
            ops::load_global_u32_if(reinterpret_cast<const unsigned*>(in), live, 0));
      });
    }

    if (wait_image) arena.publication.acquire(version);
    wait_image = false;
    const auto row = 16 * (live ? lane + (implicit ? 0u : (lane & ~3u)) : 0u);

#pragma unroll 1
    for (unsigned rect = 0; rect < rectangles; ++rect) {
      const auto number = run.tile * rectangles + rect;
      const auto first = number * height * 16;
      const auto slot = service.received.stage();
      const auto edge = phase.address.z + slot * sizeof(resource::Credit);
      const unsigned landing = phase.address.x + slot * (arena.route.read_pitch / kRanks);
      Gradient<Depth, Reverse> gradient;
      Target second{};
#pragma unroll 1
      for (unsigned offset = 0; offset < height * 16; offset += steps) {
        const auto local = rect * height * 16 + offset;
        const auto bank = z + (Reverse ? (local & (phase.control.w - 1)) : 0u);
        issue(bank, first + offset, steps, phase, local ? first + offset : 0u, local > 16, !local,
              !Reverse && rect + 1 == rectangles && offset + steps == height * 16);
        if (active && !offset) {
          if constexpr (Depth > 1) {
            const auto axis = box.axis(Depth - 2);
            const auto digit = (digits >> (8 * (Depth - 2))) & 255;
            second = Target::of(args, axis, term, digit, source, token, live);
          }
          if constexpr (Depth > 1 || Reverse) {
            resource::Credit::acquire(edge + offsetof(resource::Credit, ready),
                                      service.received.parity());
          }
          gradient.bind(weights, digits, landing + row);
        }
        ops::mbar_wait_suspended(phase.control.y, service.input_phase);
        service.input_phase ^= 1;
        ops::after_tensor_handoff();
        ops::TensorWords8 coefficients{};
        if (active) {
          Secondary group;
          const auto mass = ops::smem_addr(&arena) + Image::kMass + 4 * (first + offset);
#pragma unroll 1
          for (unsigned j = 0; j < steps; j += 16) {
            const auto column = (offset + j) / 16;
            const auto value = gradient.line(bank + (rank << 21) + j, mass + 4 * j,
                                             __uint_as_float(scalar), column, coefficients);
            if constexpr (Depth > 1) {
              if constexpr (Reverse)
                second.add(column, value);
              else
                group.push(value);
            }
          }
          if constexpr (Depth > 1 && !Reverse) group.drain(second, offset / 16, steps / 16);
        }
        if constexpr (Reverse) {
          ops::write_tensor_words({z + phase.control.w + (rank << 21)}, coefficients);
          ops::tensor_writes_done();
        }
      }

      if constexpr (Depth > 1 || Reverse) {
        if (active) {
          resource::Credit::release(edge + offsetof(resource::Credit, free), issuer);
          service.received.advance(2);
        }
      }
      if (rect + 1 < rectangles) {
        digits = ops::load_shared_u32(ops::smem_addr(arena.bands + number + 1));
      }
      if (active) gradient.drain(args, box, term, source, token, live);
    }
    if constexpr (Reverse) {
      const auto width = rectangles * height * 16;
      issue(z, 0, 0, phase, (run.tile + 1) * width, width > 16, false, true);
      ops::mbar_wait_suspended(phase.control.y, service.input_phase);
      service.input_phase ^= 1;
      ops::after_tensor_handoff();
    }

    ++stripe;
  }

  template <bool Digit, bool Value>
  __device__ void run(const Snapshot& item, unsigned count, const PhaseRecord& phase,
                      unsigned version, bool& wait_image) {
    const auto lane = ops::lane_index();
    const auto quarter = phase.control.z;
#pragma unroll 1
    for (unsigned index = 0; index < count; ++index) {
      const auto code = item.field(index, 0);
      const auto run = ReadRun::decode(code);
      const auto origin = item.field(index, 1);
      const auto writer = item.field(index, 2);
      const auto first = item.field(index, 3);
#pragma unroll 1
      for (unsigned rep = 0; rep < run.repeats; ++rep) {
        const auto ref = run.ref + rep * kRanks * 2;
        const auto length = rep + 1 == run.repeats ? run.last : kRows * kRanks;
        unsigned pair = 0;
        if (ref < InstructionBatch::kPackets) {
          const auto packet = ref + 2 * quarter + lane / 16;
          pair = item.pair(packet, (lane / 2) & 7, quarter * kRows + lane < length);
        }
        const auto rows = ReadRows::of(ref, length, quarter, lane, pair);
        const auto id = lane < rows.count ? rows.id : 0;
        if constexpr (Digit)
          digits(rows, origin, first, run.tile, phase);
        else if constexpr (Value)
          values(rows, writer + id, phase);
        else
          differentiate(run, code >> 28, first, writer + id, origin + id, rows, phase, version,
                        wait_image);
      }
    }
  }
};
}  // namespace fsla::carry::pullback
