// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The logical panel stream and its physical operands for a single pullback CTA.
#pragma once

#include "common/row_divisor.cuh"
#include "intra_backward/blackwell/storage.cuh"

namespace fsla::intra_backward::blackwell {

//: FIXED by CUtensorMap alignment and size.
struct alignas(64) Map {
  unsigned char data[128];
};

struct Routing {
  Map map[Layout::kMaxLevels];
  const std::uint8_t* digits[Layout::kMaxLevels];
  const float* scales[Layout::kMaxLevels];
};

struct Family {
  Level levels[Layout::kMaxLevels];
  int input_step, output_step;
  layout::Placement full, tail;
};

//: Only populated extents are decoded. Compute each reciprocal once per launch.
struct Divisors {
  struct Counts {
    RowDivisor replicas, windows, jobs;

    static Counts of(const layout::Extent& e) {
      if (!e.windows) return {};
      return {RowDivisor::of(e.replicas), RowDivisor::of(e.windows), RowDivisor::of(e.jobs)};
    }
  };

  Counts full, tail;
  RowDivisor repeats[layout::kFamilies];

  static Divisors of(const layout::Grid& grid) {
    Divisors d{};
    d.full = Counts::of(grid.full);
    d.tail = Counts::of(grid.tail);
    for (int i = 0; i < grid.families; ++i) d.repeats[i] = RowDivisor::of(grid.stripes[i].repeats);
    return d;
  }
};

struct Arguments {
  Divisors divisors;
  Routing read, write;
  Map owner_dy, owner_v, stream_dy, stream_v;
  const float *inverse, *dd;
  float *d_read[Layout::kMaxLevels], *d_write[Layout::kMaxLevels], *d_values;
  const std::int32_t* masks[(layout::kTerms + 1) * Layout::kMaxLevels];
  int widths[Layout::kMaxLevels];
  RowDivisor heads;
  int tokens, logical, window, channels, terms, digits;
  layout::Grid grid;
  Family family[layout::kFamilies];
};

struct Item {
  int panel, owner, term;
  resource::Ring vector, route;
  bool first, last, final_owner;
};

//: Adjacent tiles of one term share a credit. A stream of singletons instead
//: alternates the two physical slots, including across owner and panel boundaries.
struct Batch {
  int index, count;
  bool paired;

  __device__ bool opens() const { return !(index & 1); }

  __device__ bool closes() const { return !opens() || index + 1 == count; }

  __device__ int depth() const { return paired ? 1 : 2; }

  __device__ unsigned stage(resource::Ring cursor) const { return paired ? 0u : cursor.stage(); }

  __device__ unsigned tile(resource::Ring cursor) const { return stage(cursor) + (index & 1); }
};

struct Walk {
  const Arguments& args;
  const layout::Stripe& stripe;
  const Family& family;
  const layout::Placement& pitch;
  layout::Work work;
  int start;
  ops::SmemAddr origin;
  unsigned tensor;

  __device__ static Walk open(const Arguments& args, int block, ops::SmemAddr origin,
                              unsigned tensor) {
    const auto w = args.grid.work(block, args.divisors);
    const auto& family = args.family[w.stripe];
    const auto& pitch = block < args.grid.full_ctas ? family.full : family.tail;
    return {args, args.grid.stripes[w.stripe], family, pitch,
            w,    w.window * args.window,      origin, tensor};
  }

  //: A 16-digit arm fits the entire level range even when the stripe also owns dV.
  static_assert(Layout::kMaxLevels * (Layout::kBlockDigits + Layout::kSliceColumns)
                    + 2 * Layout::kSliceChannels
                <= layout::kPool);

  template <int Depth, bool Narrow>
  __device__ int omitted() const {
    if constexpr (Narrow && Depth > 1) return Depth;
    return stripe.targets == 1 && !stripe.value ? stripe.level : Depth;
  }

  template <bool Narrow>
  __device__ bool target(int l) const {
    return Narrow || (l >= stripe.level && l < stripe.level + stripe.targets);
  }

  template <int Depth, bool Narrow>
  __device__ Batch coefficients(const Item& at, int level) const {
    const int levels = Narrow ? Depth : stripe.targets;
    return {Narrow ? level : level - stripe.level, levels + (stripe.value && at.last),
            (Narrow && Depth > 1) || levels + stripe.value > 1};
  }

  __device__ int owned(int n) const {
    return start + (stripe.query ? work.block - n : work.block + n) * kRows;
  }

  __device__ int plane(int term, bool query) const {
    return query ? work.writer * args.terms + work.first_term + term : work.writer;
  }

  __device__ int rows(int p) const { return work.active(p, stripe.query); }

  __device__ int copies() const { return stripe.query ? 1 : stripe.terms; }

  __device__ unsigned column(int n) const { return n * stripe.columns(); }

  __device__ unsigned input(int n, int slice) const {
    return column(n) + stripe.outputs + slice * Layout::kSliceColumns;
  }

  __device__ ops::SmemAddr vector(int stage) const { return origin + pitch.stream(stage); }

  __device__ ops::SmemAddr route(int stage) const { return origin + pitch.route(stage); }

  template <int Depth>
  __device__ ops::SmemAddr scalar(int stage, int index) const {
    return origin + pitch.scale_offset + ((Depth + 1) * stage + index) * kPanel * sizeof(float);
  }

  __device__ ops::SmemAddr seed(int which, int index) const {
    const int count = stripe.query ? kRows : kPanel;
    return origin + pitch.seed_offset + (index * 2 + which) * count * sizeof(float);
  }

  //: Supply and conversion advance once per transfer. Tensor and scalar workers reuse the
  //: physical generations across owners and release each stage only on its last visit.
  template <class F>
  __device__ void each(F visit) const {
    resource::Ring vector{}, route{};
#pragma unroll 1
    for (int p = work.begin; p < work.end; ++p) {
      const int active = rows(p);
#pragma unroll 1
      for (int n = 0; n < active; ++n) {
        auto row = route;
#pragma unroll 1
        for (int t = 0; t < stripe.terms; ++t) {
          const bool last = t + 1 == stripe.terms;
          visit(Item{p, n, t, vector, row, t == 0, last, n + 1 == active});
          if (!stripe.query || last) row.advance(pitch.stages);
        }
        if (n + 1 == active) route = row;
      }
      vector.advance(stripe.depth);
    }
  }
};

}  // namespace fsla::intra_backward::blackwell
