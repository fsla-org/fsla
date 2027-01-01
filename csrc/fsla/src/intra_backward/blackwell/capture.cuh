// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Score-gradient and Gram capture. Each warp owns 32 rows by 16 opposite tokens.
#pragma once

#include "common/atoms/memory.cuh"
#include "common/static_for.cuh"
#include "intra_backward/blackwell/coefficient.cuh"
#include "intra_backward/blackwell/owner.cuh"

namespace fsla::intra_backward::blackwell {

//: One warp reads a contiguous half panel. All vector stages cover whole physical panels.
__device__ __forceinline__ ops::TensorRun load_half(ops::SmemAddr base) {
  constexpr int kHalf = kPanel / 2;
  ops::TensorRun run;
#pragma unroll
  for (int i = 0; i < kHalf; i += 4) {
    const auto v = ops::load_shared_v4(base + i * sizeof(float));
    run.values[i] = __uint_as_float(v.x);
    run.values[i + 1] = __uint_as_float(v.y);
    run.values[i + 2] = __uint_as_float(v.z);
    run.values[i + 3] = __uint_as_float(v.w);
  }
  return run;
}

template <int kDepth, bool Narrow>
struct Capture {
  const Walk& job;
  Handoffs& edges;
  int quarter, half, lane;
  resource::Ring grams{}, weight{};
  resource::Visit<1> dot{};
  static constexpr int kHalf = kPanel / 2;

  __device__ ops::TensorAddress column(int col) const {
    return lane_column(job.tensor, quarter, col);
  }

  __device__ void publish(const ops::TensorWords8& x, Batch batch) {
    auto& dst = edges.packed[batch.stage(weight)];
    if (batch.opens()) {
      dst.reserve(weight.parity());
      ops::after_tensor_handoff();
    }
    ops::write_tensor_words(column(kPacked + batch.tile(weight) * kHalf + half * (kHalf / 2)), x);
    if (batch.closes()) {
      ops::tensor_writes_done();
      ops::before_tensor_handoff();
      signal(dst.ready, !lane);
      weight.advance(batch.depth());
    }
  }

  __device__ ops::TensorRun receive(resource::Credit& src, unsigned phase, int col) const {
    src.acquire(phase);
    ops::after_tensor_handoff();
    return ops::read_tensor_run(column(col + half * kHalf));
  }

  //: Scalar readers later return separate credits. Only the TMEM contents retire here.
  __device__ void done(resource::Credit& src) const {
    ops::tensor_reads_done();
    ops::before_tensor_handoff();
    signal(src.free, !lane);
  }

  __device__ ops::TensorRun gradient(const Item& at) {
    const bool q = job.stripe.query;
    const int row = quarter * ops::kBallotLanes + lane;
    const int token = job.owned(at.owner) + row;
    const int first = half * kHalf;
    ops::TensorRun inverse, mass;
    if (q) {
      const bool live = token < job.args.logical;
      const float r = ops::load_shared_f32_if(job.seed(0, at.owner) + row * sizeof(float), live);
      const float dd = ops::load_shared_f32_if(job.seed(1, at.owner) + row * sizeof(float), live);
#pragma unroll
      for (int i = 0; i < kHalf; ++i) {
        inverse.values[i] = r;
        mass.values[i] = dd;
      }
    } else {
      inverse = load_half(job.seed(0, at.vector.stage()) + first * sizeof(float));
      mass = load_half(job.seed(1, at.vector.stage()) + first * sizeof(float));
    }
    auto scores = receive(edges.dot, dot.parity(), kDot);
    done(edges.dot);
    dot.advance();
#pragma unroll
    for (int i = 0; i < kHalf; ++i)
      scores.values[i] = __fmaf_rn(scores.values[i], inverse.values[i], mass.values[i]);
    const int block = job.owned(at.owner);
    const int panel = job.start + at.panel * kPanel;
    const bool interior = q ? panel <= block - kPanel && block <= job.args.logical - kRows
                            : block <= panel - kRows && panel <= job.args.logical - kPanel;
    if (!interior) {
#pragma unroll
      for (int i = 0; i < kHalf; ++i) {
        const int opposite = panel + first + i;
        const int query = q ? token : opposite, key = q ? opposite : token;
        if (query >= job.args.logical || key > query) scores.values[i] = 0.f;
      }
    }
    return scores;
  }

  using Term = Coefficients<kDepth>;

  __device__ ops::TensorWords8 value_coefficient(const Item& at, ops::TensorRun sum) const {
    const int first = half * kHalf;
    const auto inverse = load_half(job.seed(0, at.vector.stage()) + first * sizeof(float));
    const int key = job.owned(at.owner) + quarter * ops::kBallotLanes + lane;
#pragma unroll
    for (int j = 0; j < kHalf; ++j) {
      const int query = job.start + at.panel * kPanel + first + j;
      const bool live = key <= query && query < job.args.logical;
      sum.values[j] = live ? sum.values[j] * inverse.values[j] : 0.f;
    }
    return Term::pack(sum);
  }

  __device__ void run() {
    if (job.stripe.query) ops::mbar_wait_suspended(ops::smem_addr(&edges.owner_vectors), 0);
    //: A nonfinal term can leave its second packed batch in this lane until the
    //: next Gram capture. That next route fits because the ring holds at least two.
    static_assert(Layout::kLeastDepth >= 2);
    const int targets = Narrow ? kDepth : job.stripe.targets;
    const bool value = ops::warp_uniform(job.stripe.value) != 0;
    ops::TensorWords8 third{}, fourth{};
    ops::TensorRun seed{}, sum{};
    job.each([&](const Item& at) {
      auto& vector = edges.vectors[at.vector.stage()];
      auto& route = edges.route[at.route.stage()].converted;
      const bool query = job.stripe.query;
      auto scales = [&] {
        route.acquire(at.route.parity());
        const auto base = job.scalar<kDepth>(at.route.stage(), kDepth);
        return load_half(base + half * kHalf * sizeof(float));
      };
      if (at.first) {
        vector.acquire(at.vector.parity());
        if (Narrow || targets) seed = gradient(at);
        //: Query terms share the opposing write panel and its scale product.
        if (query) {
          const auto scale = scales();
#pragma unroll
          for (int j = 0; j < kHalf; ++j) seed.values[j] *= scale.values[j];
        }
        if (value) sum = {};
      }
      const auto scale = query ? ops::TensorRun{} : scales();

      //: Group actual emissions in pairs, including across an omitted differentiated level.
      const int skip = job.omitted<kDepth, Narrow>();
      const int count = kDepth - (skip < kDepth);
      Term term;
#pragma unroll
      for (int i = 0; i < kDepth; i += 2) {
        if (i < count) {
          const Batch batch{i, count, count > 1};
          const unsigned first = batch.stage(grams);
          const bool both = i + 1 < count;
          edges.grams[first].acquire(grams.parity());
          ops::after_tensor_handoff();
          const auto a = ops::read_tensor_run(column(kGram + first * kPanel + half * kHalf));
          ops::TensorRun b{};
          if (both) b = ops::read_tensor_run(column(kGram + (first ^ 1) * kPanel + half * kHalf));
          done(edges.grams[first]);
          grams.advance(batch.depth());
          //: Return the Gram credit before waiting to overwrite the coefficient pair.
          if (kDepth > 2 && i == 0 && !at.first && targets > 2) {
            publish(third, Batch{2, targets, true});
            if (targets == 4) publish(fourth, Batch{3, targets, true});
          }
          term.gram[i] = Term::template decode<Narrow>(a);
          if (i + 1 < kDepth && both) term.gram[i + 1] = Term::template decode<Narrow>(b);
        }
      }

      ops::TensorRun weight = seed;
      if (!query && (Narrow || targets)) {
#pragma unroll
        for (int j = 0; j < kHalf; ++j) weight.values[j] *= scale.values[j];
      }
      if (count < kDepth) {
        term.single(weight);
        publish(Term::pack(term.gram[0]), Batch{0, 1, false});
      } else {
        term.form(weight, scale, sum, value, Narrow || targets);
#pragma unroll
        for (int i = 0; i < kDepth; ++i)
          if (job.target<Narrow>(i)) {
            const auto batch = job.coefficients<kDepth, Narrow>(at, i);
            const auto words = Term::pack(term.gram[i]);
            if (batch.index == 2) third = words;
            if (batch.index == 3) fourth = words;
            if (kDepth <= 2 || batch.index < 2) publish(words, batch);
          }
      }
      if (at.last) {
        //: The reciprocal scales the complete value score before BF16 packing.
        //: The last pair stays private while the previous contraction finishes.
        ops::TensorWords8 dv{};
        if (value) dv = value_coefficient(at, sum);
        if (kDepth > 2 && targets > 2) {
          publish(third, Batch{2, targets + value, true});
          if (targets == 4) publish(fourth, Batch{3, targets + value, true});
        }
        if (value)
          publish(dv, job.coefficients<kDepth, Narrow>(
                          at, Narrow ? kDepth : job.stripe.level + job.stripe.targets));
      }
      //: A query route spans all terms. Fence its reads once at the last reader.
      if (at.final_owner && (!job.stripe.query || at.last)) {
        ops::async_fence();
        signal(route.free, !lane);
        if (at.last) signal(vector.free, !lane);
      }
    });
  }
};

}  // namespace fsla::intra_backward::blackwell
