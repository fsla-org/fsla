// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One worker consumes a stream through both physical phase assignments.
#pragma once

#include "common/carry/scan_gradient.cuh"
#include "common/carry/scan_image.cuh"
#include "carry/blackwell/state.cuh"
#include "common/carry/deposit.cuh"
#include "common/carry/reduction.cuh"

namespace fsla::carry::pullback {

using carry::blackwell::Layout;
using carry::blackwell::CarryPrefix;
using carry::blackwell::StripeTurn;
using carry::blackwell::kTurnPairs;
using carry::PageCursor;
using carry::WorkerScratch;
using carry::PhaseRecord;
using carry::Snapshot;
using carry::ScanControl;
using carry::RankRecord;
using carry::FoldPackets;
using carry::FoldGeometry;
using carry::FoldTiles;
using carry::ReadRun;
using carry::ReadRows;
using carry::InstructionBatch;

template <int Depth, unsigned Share, bool Reverse>
struct Worker {
  using Shape = plan::CarryShapeLayout<Share>;
  using Image = EntryImage<Share>;
  using Owner = carry::blackwell::StateOwner<Share, Image>;
  static constexpr unsigned kRows = ops::kBallotLanes;
  static constexpr unsigned kRanks = Layout::kStreamWarps;
  static constexpr unsigned kLines = Share / 8;

  CarryPrefix& arena;
  WorkerScratch& scratch;
  unsigned team, rank, slice;
  const std::conditional_t<Reverse, ReverseInputs, Inputs>& args;
  bool issuer;
  PageCursor page;
  unsigned folded = 0, loaded = 0, completed = 0;

  __device__ static void prepare(CarryPrefix& arena, WorkerScratch& scratch, FoldGeometry geometry,
                                 unsigned team, unsigned rank) {
    const auto& scan = arena.scan;
    const auto& route = arena.route;
    const auto base = ops::smem_addr(&arena);
    const ops::SmemAddr coords = base + Image::kControl + offsetof(ScanControl, coordinates)
                                 + Layout::kCoordinates * (team * kRanks + rank);
    auto& stage = arena.stage[team];
    const auto bar = ops::smem_addr(&stage.digits[rank]);
    const auto ids = FoldPackets::of(geometry, rank);
    const auto panel = base + scan.operand + team * scan.deposit_bytes;
    const auto input = FoldTiles::input(team);
    scratch.fold[rank] = {
        {panel, panel + 2 * route.panel_bytes + rank * (route.fold_pitch / kRanks), coords, bar},
        {arena.tensor + input, ops::smem_addr(&stage.done[0]), rank & (geometry.banks - 1),
         ids.first | (ids.shift << 8)}};

    const auto local = team & (route.workers - 1);
    const auto landing = base + scan.operand
                         + (route.concurrent() ? route.workers * scan.deposit_bytes : 0)
                         + local * route.read_pitch + rank * (route.read_pitch / kRanks);
    const auto slab =
        base + scan.seeds + resource::shard_index(local, Shape::kPartialSlots) * scan.seed_bytes;
    scratch.read[rank] = {
        {landing, coords, bar,
         arena.tensor + scan.result
             + (Reverse ? resource::shard_index(local, Shape::kPartialSlots) : local)
                   * scan.result_stride},
        {slab, ops::smem_addr(&stage.read_done), rank ^ local, scan.columns}};
  }

  __device__ bool operands_ready(bool issue, unsigned id, unsigned threads) const {
    ops::before_tensor_handoff();
    if (issue) {
      ops::rendezvous_group(id, threads);
      ops::after_tensor_handoff();
    } else {
      ops::rendezvous_arrive(id, threads);
    }
    return issue;
  }

  __device__ void fold(const Snapshot& item, unsigned row, const PhaseRecord& phase) {
    const auto product = [&](const unsigned*, unsigned offset, bool live) {
      float scale[Depth];
      static_for<Depth>([&](auto i) {
        const auto* plane = static_cast<const unsigned*>(ops::gather_wide_here(
            (Reverse ? args.read_scale[i] : args.write_scale[i]), offset, 4u));
        scale[i] = __uint_as_float(ops::load_global_u32_if(plane, live, 0));
      });
      float f = args.unit;
      static_for<Depth>([&](auto i) { f = __fmul_rn(f, scale[i]); });
      return f;
    };
    carry::deposit<Depth, Share, true, Reverse>(*this, item, row, phase, Image::kControl, product);
  }

  __device__ ops::SmemAddr turn() const {
    if constexpr (Shape::kPartialSlots == Layout::kSchedulers) return 0;
    return arena.route.concurrent() ? 0 : ops::smem_addr(&arena.turns[team].barrier);
  }

  //: Eight adjacent channels per lane. Shuffle the token ID before changing
  //: ownership. An inactive row still supplies a zero vector to its MMA.
  __device__ void stage(ReadRows rows, unsigned token, ops::SmemAddr slab,
                        ops::SmemAddr gate) const {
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
    if (gate) StripeTurn::acquire(gate, 1u ^ (team / kTurnPairs));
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
                        unsigned previous, bool add) const {
    const bool elected = ops::lane_all(phase.control.z == kRanks - 1);
    if (operands_ready(elected, 1 + 2 * team, kRows * kRanks)) {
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
    }
  }

  //: The writer contribution is complete before the transpose borrows
  //: the rank's retired digit landing. Values return to token-major order.
  __device__ void drain_values(const PhaseRecord& phase, unsigned token, ReadRows rows) const {
    const auto lane = ops::lane_index();
    const auto width = args.writers.channels;
    const unsigned first = slice * Share;
    const auto result = phase.address.w + phase.control.w + 8 + (rank << 21);
    float* out[2];
    static_for<2>([&](auto t) {
      const auto target = ops::lane_broadcast(token, 16 * t + lane / 2);
      out[t] =
          ops::pin_address(args.d_values + std::uint64_t{target} * width + first + 4 * (lane % 2));
    });
    static_for<Shape::kParts>([&](auto part) {
      const unsigned start = first + 32 * part;
      if (start < width) {
        const auto values = ops::read_tensor_words({result + 32 * part});
        ops::tensor_reads_done();
        carry::ChannelDrain::reduce<decltype(part)::value>(values, phase.address.x, out, 1.0f,
                                                           start, width, rows.count, lane, lane);
      }
    });
  }

  //: The destination is owned until every rank retires its channel dot.
  //: The next operand rendezvous also protects the result from early reuse.
  __device__ void contract(const Snapshot& item, unsigned index, const PhaseRecord& phase,
                           unsigned version, bool& wait_image) {
    const auto code = item.field(index, 0);
    const auto run = ReadRun::decode(code);
    const unsigned term = code >> 28;
    const unsigned origin = item.field(index, 1), writer = item.field(index, 2);
    const unsigned first_digits = item.field(index, 3);
    const unsigned quarter = phase.control.z;
    const auto raw = phase.address.x;
    const auto coords = phase.address.y;
    const auto bar = phase.address.z;
    const auto z = phase.address.w;
    const auto slab = phase.control.x;
    const auto gate = turn();
    const auto& box = arena.traversal[1];
    const unsigned rectangles = ops::warp_uniform(arena.scan.rectangles);
    const unsigned height = ops::warp_uniform(arena.scan.height);
    const auto steps = Reverse ? 16u : min(phase.control.w, height * 16);
    const bool implicit = ops::lane_all(run.ref >= InstructionBatch::kPackets);
    const auto table = ops::smem_addr(arena.layouts[1].axes);
    const auto repeats = ops::warp_uniform(run.repeats);

#pragma unroll 1
    for (unsigned rep = 0; rep < repeats; ++rep) {
      const auto lane = ops::lane_index();
      const auto ref = run.ref + rep * kRanks * 2;
      const auto length = rep + 1 == repeats ? run.last : kRows * kRanks;
      unsigned pair = 0;
      if (!implicit) {
        const auto packet = ref + 2 * quarter + lane / 16;
        pair = item.pair(packet, (lane / 2) & 7, quarter * kRows + lane < length);
      }
      const auto rows = ReadRows::of(ref, length, quarter, lane, pair);
      const bool live = lane < rows.count;
      const bool active = ops::lane_any(live);
      const auto id = live ? rows.id : 0;
      const unsigned token = writer + id, source = origin + id;
      const auto value_row =
          Reverse ? arena.value_origin + (token - box.writer * args.tokens) * args.writers.heads
                  : token;
      const auto scalar =
          Reverse ? __float_as_uint(float(slice == 0))
                  : ops::load_global_u32_if(reinterpret_cast<const unsigned*>(args.dd) + token,
                                            live & (slice == 0), 0);
      const auto launch = [&](unsigned digits) {
        if constexpr (Depth > 1 || Reverse) {
          ops::async_fence();
          ops::warp_sync();
          if (active && issuer) {
            carry::DigitTransfer<Depth> transfer{};
            transfer.group_bytes = 64 * Depth;
            transfer.leading_stride = carry::DigitTransfer<Depth>::group_stride(16);
            static_for<Depth>([&](auto j) {
              const auto axis = ops::load_shared_u32(table + 4 * j);
              const auto map = ((axis >> 11) & 31) + unsigned(implicit) * carry::DigitMaps::kWidths;
              transfer.handle[j] = args.readers.slots + map;
              transfer.raw[j] = raw + 32 * kRows * j;
            });
            unsigned x[Depth];
            static_for<Depth>([&](auto j) { x[j] = (digits >> (8 * j)) & 240; });
            transfer.start(x, rows.count, implicit, origin + rows.first, coords, bar);
          }
          ops::warp_sync();
        }
      };
      if constexpr (Depth > 1 || Reverse)
        ops::store_shared_u32_if(coords + 4 * lane, carry::PacketRows::coordinate(origin, id, live),
                                 active & !implicit);
      unsigned digits = first_digits;
      launch(digits);
      float weights[Depth];
      if constexpr (Depth > 1 || Reverse) {
        static_for<Depth>([&](auto j) {
          const auto axis = box.axis(j);
          const auto* in = (Reverse ? args.write_scale[axis] : args.read_scale[axis]) + source;
          weights[j] = __uint_as_float(
              ops::load_global_u32_if(reinterpret_cast<const unsigned*>(in), live, 0));
        });
      }
      stage(rows, value_row, slab, gate);
      if (wait_image) arena.publication.acquire(version);
      wait_image = false;
      const auto row = raw + 16 * (live ? lane + (implicit ? 0u : (lane & ~3u)) : 0u);

#pragma unroll 1
      for (unsigned rect = 0; rect < rectangles; ++rect) {
        const auto number = run.tile * rectangles + rect;
        const auto first = number * height * 16;
        Gradient<Depth, Reverse> gradient;
        Target second{};
#pragma unroll 1
        for (unsigned offset = 0; offset < height * 16; offset += steps) {
          const auto local = rect * height * 16 + offset;
          const auto bank = z + (Reverse ? (local & (phase.control.w - 1)) : 0u);
          issue(bank, first + offset, steps, phase, local ? first + offset : 0u, local > 16);
          if (active && !offset) {
            if constexpr (Depth > 1) {
              const auto axis = box.axis(Depth - 2);
              const auto digit = (digits >> (8 * (Depth - 2))) & 255;
              second = Target::of(args, axis, term, digit, source, token, live);
            }
            if constexpr (Depth > 1 || Reverse) {
              ops::mbar_wait_suspended(bar, loaded);
              loaded ^= 1;
            }
            gradient.bind(weights, digits, row);
          }
          ops::mbar_wait_suspended(phase.control.y, completed);
          completed ^= 1;
          ops::after_tensor_handoff();
          ops::TensorWords8 coefficients{};
          if (active) {
            const auto mass = ops::smem_addr(&arena) + Image::kMass + 4 * (first + offset);
#pragma unroll 1
            for (unsigned j = 0; j < steps; j += 16) {
              const auto column = (offset + j) / 16;
              const auto value = gradient.line(bank + (rank << 21) + j, mass + 4 * j,
                                               __uint_as_float(scalar), column, coefficients);
              if constexpr (Depth > 1) second.add(column, value);
            }
          }
          if constexpr (Reverse) {
            ops::write_tensor_words({z + phase.control.w + (rank << 21)}, coefficients);
            ops::tensor_writes_done();
          }
        }

        if (rect + 1 < rectangles) {
          digits = ops::load_shared_u32(ops::smem_addr(arena.bands + number + 1));
          launch(digits);
        }
        if (active) gradient.drain(args, box, term, source, token, live);
      }
      if constexpr (Reverse) {
        const auto width = rectangles * height * 16;
        issue(z, 0, 0, phase, (run.tile + 1) * width, width > 16);
        ops::mbar_wait_suspended(phase.control.y, completed);
        completed ^= 1;
        ops::after_tensor_handoff();
        if (active) drain_values(phase, value_row, rows);
      }
      ops::before_tensor_handoff();
      if (gate) {
        StripeTurn::release(gate, ops::lane_index());
        //: A single rank cannot observe its own old parity on the next claim.
        join(9 + team, 128);
      }
    }
  }

  template <bool Read>
  __device__ void consume(unsigned version, unsigned row = 0) {
    bool wait_image = Read;
    const auto& record = Read ? scratch.read[rank] : scratch.fold[rank];
    const auto phase_base = ops::smem_addr(&record);
    const auto slot_base = ops::smem_addr(&arena) + Image::kControl + ScanControl::rank(team, rank)
                           + offsetof(RankRecord, position);
#pragma unroll 1
    for (;;) {
      page.acquire();
      const unsigned count = ops::warp_uniform(ops::load_shared_u32(page.base));
      if (!count) break;
      ops::store_shared_u32_if(slot_base, page.visit.position, issuer);
      ops::store_shared_u32_if(slot_base + 4, page.flip, issuer);
      ops::warp_sync();
      const PhaseRecord phase{ops::load_shared_v4(phase_base),
                              ops::load_shared_v4(phase_base + sizeof(uint4))};
      const auto lane = ops::lane_index();
      const auto slot = ops::taken_here((lane % 16) >> 2);
      const auto offset = ops::taken_here(4 * lane);
      const Snapshot item{ops::load_shared_u32_if(
                              page.base + offsetof(InstructionBatch, work) + offset, slot < count),
                          page.payload()};
      if constexpr (Read) {
#pragma unroll 1
        for (unsigned index = 0; index < count; ++index)
          contract(item, index, phase, version, wait_image);
      } else {
        fold(item, row, phase);
      }
      page.visit.position = ops::load_shared_u32(slot_base);
      page.flip = ops::load_shared_u32(slot_base + 4);
      page.release(issuer);
    }
    page.release(issuer);

    if constexpr (Read) {
      if (wait_image) arena.publication.acquire(version);
      if constexpr (Shape::kPartialSlots < Layout::kSchedulers) {
        if (!arena.route.concurrent()) {
          join(9 + team, 128);
          if (!rank) arena.turns[team].finish(team / kTurnPairs, ops::lane_index());
        }
      }
    } else {
      const auto last = folded - 1;
      ops::mbar_wait_suspended(
          ops::smem_addr(&arena.stage[team].done[resource::Stages<2>::stage(last)]),
          resource::Stages<2>::parity(last));
      ops::after_tensor_handoff();
    }
  }

  __device__ static void join(unsigned id, unsigned participants) {
    ops::before_tensor_handoff();
    ops::rendezvous_group(id, participants);
    ops::after_tensor_handoff();
  }

  __device__ static void join_workers() { join(15, Layout::kWorkers * kRows); }

  __device__ void pad() const {
    if (slice) return;
    const auto& route = arena.route;
    const unsigned used = 32 * route.banks * route.fragment;
    const unsigned padding = ops::warp_uniform(route.panel_bytes - used);
    if (!padding) return;
    const auto base =
        ops::smem_addr(&arena) + arena.scan.operand + team * arena.scan.deposit_bytes + used;
    const unsigned local = sizeof(uint4) * (rank * kRows + ops::lane_index());
#pragma unroll 1
    for (unsigned j = 0; j < padding; j += sizeof(uint4) * kRows * kRanks) {
      ops::store_shared_u128_if(base + j + local, {}, j + local < padding);
      ops::store_shared_u128_if(base + route.panel_bytes + j + local, {}, j + local < padding);
    }
    ops::async_fence();
  }

  //: The entry snapshot and its TMEM source have separate retirement edges.
  //: Protect the input arena as a whole when the sequential phases overlay.
  __device__ void run(carry::ScanClock clock) {
    const auto& route = arena.route;
    const auto workers = [&] { return ops::load_shared_u32(ops::smem_addr(&route.workers)); };
    const auto owner = [&] { return Owner{team, rank, ops::lane_index(), slice}; };
    const auto record = ops::smem_addr(&arena) + Image::kControl + ScanControl::rank(team, rank)
                        + offsetof(RankRecord, window);
    const auto state = [&](auto input) {
      if constexpr (Reverse) {
        const auto source = owner();
        Adjoint<Depth, Share, Image> adjoint{args, source, arena};
        if (clock.boundary) adjoint.template channels<decltype(input)::value>();
        if constexpr (decltype(input)::value)
          adjoint.template mass<Action::kInit>();
        else
          adjoint.template mass<Action::kExit>();
      } else {
        auto plane = carry::blackwell::StatePlane::of<Depth>(args, arena.traversal[0]);
        plane.template transfer<decltype(input)::value, Depth>(args, owner(), arena.mapping, arena);
      }
    };
    if (clock.boundary || Reverse) {
      state(std::true_type{});
      join_workers();
    }

#pragma unroll 1
    for (unsigned w = 0; w < clock.windows; ++w) {
      ops::store_shared_u128_if(record, {w, clock.windows, unsigned(clock.boundary), team}, issuer);
      ops::warp_sync();
      const auto version = clock.generation(w);
      const bool concurrent = workers() < Layout::kSchedulers;
      if (clock.contract(w)) {
        arena.publication.reserve(version);
        if (concurrent) join(13 + team % 2, 256);
        ops::after_tensor_handoff();
        if constexpr (Reverse) {
          const auto source = owner();
          source.publish_values(arena, route);
          Adjoint<Depth, Share, Image>{args, source, arena}.template mass<Action::kPublish>();
        } else
          owner().publish(arena, route);
        arena.publication.image.publish(ops::lane_index());
        join_workers();
      }

      if (clock.deposit(w)) {
        if (team < workers()) {
          pad();
          ops::store_shared_u32_if(record + 16, completed, issuer);
          ops::warp_sync();
          const auto first =
              Reverse ? 0u : arena.value_origin + w * Layout::kWindow * args.writers.heads;
          consume<false>(0, first);
          completed = ops::load_shared_u32(record + 16);
        }
        if (workers() == Layout::kSchedulers) join_workers();
      }
      const auto prior = ops::load_shared_v4(record);
      if (prior.z || prior.x) {
        if constexpr (Reverse) {
          if (workers() == Layout::kSchedulers && (prior.z || prior.x + 1 < prior.y)) {
            Adjoint<Depth, Share, Image>{args, owner(), arena}.template mass<Action::kSave>();
            join_workers();
          }
        }
        const auto reader_first = Layout::kSchedulers - workers();
        if (team >= reader_first) {
          consume<true>((prior.x - !prior.z) & 1);
          const auto retire = ops::load_shared_v4(record);
          if (retire.x + 1 < retire.y)
            arena.publication.release(
                (retire.x - !retire.z) & 1,
                (retire.w - (Layout::kSchedulers - workers())) * kRanks + rank, ops::lane_index(),
                Image::kBytes);
        }
        if (workers() == Layout::kSchedulers) {
          join_workers();
          if constexpr (Reverse) {
            const auto restore = ops::load_shared_v4(record);
            if (restore.z || restore.x + 1 < restore.y) {
              Adjoint<Depth, Share, Image>{args, owner(), arena}.template mass<Action::kRestore>();
              join_workers();
            }
          }
        }
      }
      w = ops::warp_uniform(ops::load_shared_u32(record));
      ops::warp_sync();
    }

    if (clock.boundary) {
      join_workers();
      state(std::false_type{});
    }
  }
};
}  // namespace fsla::carry::pullback
