// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A warp reduces both rows of each register fragment (docs/guides/blackwell/carry.md).
#pragma once

#include "carry/blackwell/expand.cuh"
#include "carry/blackwell/list.cuh"
#include "common/atoms/address.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/reduce.cuh"

namespace fsla::carry::blackwell {

struct Output {
  float* num;
  float* den;
  float scale;
};

struct ReadJobs {
  unsigned first, part, parts;

  __host__ __device__ static ReadJobs assign(unsigned reader, unsigned jobs, int lane) {
    const ops::WarpQuotient divide{lane};
    const unsigned part = divide(reader, jobs);
    const unsigned first = reader - part * jobs;
    const unsigned parts = 1 + divide(kReaders - 1 - first, jobs);
    return {first, part, parts};
  }

  __host__ __device__ constexpr bool owns(unsigned lane) const {
    return ((lane + 1) * parts - 1) / ops::kBallotLanes == part;
  }
};

template <class Bt, int Depth, int Share, int Window>
struct Drain {
  using S = Storage<Bt, Depth, Share>;
  using L = Listing<Depth, Window, true>;
  static constexpr int C = Share / 8;
  float* numerator;
  float* denominator;
  unsigned pitch, heads;
  const L& list;
  Fragment<Depth> map;
  unsigned lane, channel, first, shift;
  ops::SmemAddr image_base;
  float unit;
  const float* scales;

  struct Panel {
    uint2 bytes;
    uint2 scalar[Depth];
  };

  struct Packet {
    unsigned x, y, row, count, first_tile;
    float sx, sy;
    Panel low, high;
  };

  struct Right {
    uint2 b[C + 1];
  };

  struct Result {
    ops::TensorStripe<C> data;
    ops::TensorStripe<1> mass;
  };

  //: For a 32-aligned tile the second K16 toggles only bit four of the row.
  //: This changes the matrix line or one scalar digit, never both.
  __device__ Panel panel(const Packet& p, unsigned k, Panel* high = nullptr) const {
    Panel a{};
    const unsigned row = p.row + k;
    const auto& matrix = map.axis[0];
    const auto field = digit(list.box.origin, matrix.level) | matrix.coordinate(row);
    const auto quad = (lane & 3) * 4;
    const auto line = [&](const Axis& axis, unsigned token, unsigned digit, unsigned byte) {
      const unsigned within = Axis::within(token, digit) + byte;
      const auto tile = p.first_tile + (token >> 6);
      const auto* base = static_cast<const std::uint8_t*>(ops::gather_ptr(axis.data, within));
      return base + std::uint64_t{tile} * axis.pitch;
    };
    const auto* x = line(matrix, p.x, field, quad);
    const auto* y = line(matrix, p.y, field, quad);
    a.bytes = {*reinterpret_cast<const unsigned*>(x), *reinterpret_cast<const unsigned*>(y)};
    if (high && map.span > S::kUnit && matrix.coordinate(S::kUnit)) {
      high->bytes = {*reinterpret_cast<const unsigned*>(x + Axis::kBlockBytes),
                     *reinterpret_cast<const unsigned*>(y + Axis::kBlockBytes)};
    }
    static_for<Depth - 1>([&](auto i) {
      const auto& axis = map.axis[i + 1];
      const auto d = digit(list.box.origin, axis.level) | axis.coordinate(row);
      const auto* u = line(axis, p.x, d, d & 15);
      const auto* v = line(axis, p.y, d, d & 15);
      a.scalar[i] = {*u, *v};
      if (high && map.span > S::kUnit && axis.coordinate(S::kUnit)) high->scalar[i] = {u[1], v[1]};
    });
    return a;
  }

  //: The two token indices are relative to this head. Only the digit and factor planes include g.
  __device__ Packet fetch(ops::SmemAddr ids, unsigned count, Ticket ticket) const {
    const unsigned q = lane / 4;
    const unsigned origin = ticket.window * Window;
    Packet p{};
    p.first_tile = ticket.g * (list.words >> 1);
    p.row = (ticket.tile * list.span) ^ list.stagger;
    p.count = count;
    p.x = origin + ops::load_shared_u32_if(ids + q * 4, q < count);
    p.y = origin + ops::load_shared_u32_if(ids + q * 4 + 32, q + 8 < count);
    p.low = panel(p, 0, &p.high);
    const auto* term = scales + std::uint64_t{p.first_tile} * 64;
    p.sx = term[p.x];
    p.sy = term[p.y];
    return p;
  }

  __device__ uint2 factors(const Panel& a) const {
    float x = unit, y = unit;
    static_for<Depth - 1>([&](auto i) {
      x *= byte_value(a.scalar[i].x);
      y *= byte_value(a.scalar[i].y);
    });
    return {ops::pack_bf16x2(x, x), ops::pack_bf16x2(y, y)};
  }

  __device__ static uint4 expand(uint2 bytes, uint2 scale) {
    const auto lo = scale.x, hi = scale.y;
    const auto m = ops::byte_pairs(bytes.x);
    const auto n = ops::byte_pairs(bytes.y);
    return {ops::mul_bf16x2(m.x, lo), ops::mul_bf16x2(m.y, lo), ops::mul_bf16x2(n.x, hi),
            ops::mul_bf16x2(n.y, hi)};
  }

  __device__ unsigned line(unsigned row) const {
    return S::image_line(row, (row >> shift) & list.box.skew_mask);
  }

  __device__ Right image(unsigned position) const {
    const auto base = image_base + position * 16;
    Right b;
    static_for<C + 1>([&](auto i) { b.b[i] = ops::load_matrix_x2_transposed(base + i * 128); });
    return b;
  }

  __device__ static void contract(Result& out, uint4 a, const Right& b) {
    static_for<C>([&](auto i) { ops::register_mma(out.data.data + i * 4, a, b.b[i]); });
    ops::register_mma(out.mass.data, a, b.b[C]);
  }

  __device__ Output address(unsigned token, float scale, bool live) const {
    const auto index = first + token * heads;
    auto* num = numerator + std::uint64_t{index} * pitch;
    return {num, denominator + index, live ? scale : 0.0f};
  }

  template <unsigned Row, int Octet = 0>
  __device__ void add_channels(const Output& row, const ops::TensorStripe<Share / 8>& stripe,
                               unsigned channels) const {
    constexpr int kCount = Share / 8 - Octet;
    if (Octet == 0 && channels >= Share) {
      static_for<kCount>([&](auto j) {
        constexpr int kOffset = (Octet + decltype(j)::value) * 4 + Row * 2;
        const auto pair =
            ops::scale_f32x2(stripe.data[kOffset], stripe.data[kOffset + 1], row.scale);
        ops::red_global_add_v2_f32(row.num + 8 * (Octet + j), pair.x, pair.y);
      });
    } else {
      constexpr int kOffset = Octet * 4 + Row * 2;
      const auto pair = ops::scale_f32x2(stripe.data[kOffset], stripe.data[kOffset + 1], row.scale);
      ops::red_global_add_v2_f32(row.num + 8 * Octet, pair.x, pair.y);
      if constexpr (kCount > 2) {
        if (channels > 8 * (Octet + 1)) add_channels<Row, Octet + 1>(row, stripe, channels);
      }
    }
  }

  //: @region read_step
  template <class Pipe>
  __device__ void consume(const Packet& p, bool last, const Pipe& pipe) const {
    Result out{};
    const auto start = line(p.row);
    const auto b = image(start);
    const auto x = address(p.x, p.sx, lane / 4 < p.count);
    const auto y = address(p.y, p.sy, lane / 4 + 8 < p.count);
    Panel tail{};
    if (ops::lane_all(map.span > 32)) tail = panel(p, 32);
    const auto scale = factors(p.low);
    contract(out, expand(p.low.bytes, scale), b);
    if (ops::lane_all(map.span > S::kUnit)) {
      const auto next = image(start + S::image_step(shift, list.box.skew_mask));
      uint4 high;
      if (ops::lane_all(map.axis[0].coordinate(S::kUnit))) {
        high = expand(p.high.bytes, scale);
      } else {
        Panel changed = p.low;
        static_for<Depth - 1>([&](auto i) {
          if (map.axis[i + 1].coordinate(S::kUnit)) changed.scalar[i] = p.high.scalar[i];
        });
        high = expand(p.low.bytes, factors(changed));
      }
      contract(out, high, next);
    }
    if (ops::lane_all(map.span > 32)) {
      unsigned k = 32;
#pragma unroll 1
      while (ops::lane_any(k + 16 < map.span)) {
        const auto a = expand(tail.bytes, factors(tail));
        tail = panel(p, k + 16);
        contract(out, a, image(line(p.row + k)));
        k += 16;
      }
      contract(out, expand(tail.bytes, factors(tail)), image(line(p.row + k)));
    }
    if (last) pipe.signal(pipe.edges.image.released);
    //: @region reductions
    const unsigned available = pitch - channel;
    add_channels<0>(x, out.data, available);
    if (p.count > 8) add_channels<1>(y, out.data, available);
    if (!channel) {
      ops::red_global_add_f32(x.den, out.mass.data[0] * x.scale);
      if (p.count > 8) ops::red_global_add_f32(y.den, out.mass.data[2] * y.scale);
    }
  }

  //: A pending strip owns its registers. Refilling the private list cannot overwrite its operands.
  template <class Pipe>
  __device__ void run(const Pipe& pipe, unsigned worker) const {
    const auto ids = ops::smem_addr(S::Tiles::template get<ReaderIds>()) + worker * 128;
    typename L::template Schedule<1> schedule;
    schedule.prepare(list, 1);
    const unsigned jobs = list.tiles * list.read_terms;
    const auto part = ReadJobs::assign(worker == 0 ? 3 : (worker == 3 ? 0 : worker), jobs, lane);
    const unsigned select = part.owns(lane) ? ~0u : 0u;
    const auto ticket = [&](int w, unsigned job) {
      return Ticket{w, int(job & (list.tiles - 1)), int(job >> bits(list.tiles))};
    };
#pragma unroll 1
    for (int w = 0; w < pipe.windows; ++w) {
      unsigned job = part.first;
      auto held = schedule.fetch(list, ticket(w, job)).entry[0];
      Packet current{};
      bool have = false;
      unsigned n = 0, offset = 0, mask = 0;
      Ticket here{};
#pragma unroll 1
      for (;;) {
        if (offset >= n) {
          if (!ops::lane_any(mask != 0) && job < jobs) {
            here = ticket(w, job);
            mask = ops::reverse_bits(held.intersect() & select);
            job += kReaders;
            if (job < jobs) held = schedule.fetch(list, ticket(w, job)).entry[0];
          }
          if (ops::lane_any(mask != 0)) {
            ops::warp_sync();
            n = compact(mask, lane, 32, ids);
            ops::warp_sync();
            offset = 0;
          } else if (job < jobs)
            continue;
        }
        const bool last = offset >= n;
        Packet next;
        if (!last) next = fetch(ids + offset * 4, n - offset, here);
        if (have)
          consume(current, last, pipe);
        else {
          Turn<1>{static_cast<unsigned>(w)}.wait(pipe.edges.image.ready);
          if (last) pipe.signal(pipe.edges.image.released);
        }
        if (last) break;
        current = next;
        have = true;
        offset += 16;
      }
    }
  }

  template <class Pipe>
  __device__ static void read(const Arguments& args, unsigned block, const Pipe& pipe,
                              unsigned worker) {
    const auto box = Box<Depth>::at(args.grid, *args.record, block);
    const auto list = L::open(args, box, pipe.lane);
    const auto map = Fragment<Depth>::open(args, args.read[0], args.record->read, box, box.read,
                                           args.read_terms);
    const auto first = args.batch.first(box.head, args.tokens);
    const auto shift = digit(box.read, args.record->fold.order[0]);
    const float unit = __uint_as_float(__float_as_uint(args.unit) + (133u << 23));
    const auto* scales =
        args.read_factor
        + std::uint64_t{box.head * unsigned(args.tokens)} * unsigned(args.read_terms);
    const auto base =
        ops::smem_addr(S::Tiles::template get<Image>()) + S::image(pipe.lane & 15, 0, 0) * 16;
    const auto channel = box.slice * Share;
    auto* num = ops::pin_address(args.num + channel + 2 * (pipe.lane & 3));
    auto* den = args.den;
    const unsigned channels = ops::warp_uniform(args.channels);
    const unsigned heads = ops::warp_uniform(args.batch.heads);
    Drain{num,     den,   channels, heads, list, map,   static_cast<unsigned>(pipe.lane),
          channel, first, shift,    base,  unit, scales}
        .run(pipe, worker);
  }
};

}  // namespace fsla::carry::blackwell
