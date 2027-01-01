// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The copy and conversion roles for intra gradients.
#pragma once

#include "common/atoms/copy.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "intra_backward/blackwell/walk.cuh"

namespace fsla::intra_backward::blackwell {

template <int kDepth, int Widest>
struct Supply {
  const Walk& job;
  Handoffs& edges;
  bool lead;

  //: The map spans eight live channels at a time. A trailing K half outside the true pitch lands zeros.
  template <int Rows>
  __device__ void vectors(ops::SmemAddr dst, const Map& map, int token, ops::SmemAddr bar) const {
    const int batch = job.args.heads.quotient(job.work.writer);
    const int head = job.work.writer - batch * job.args.heads.size;
    const int line = batch * job.args.tokens + token;
#pragma unroll 1
    for (int i = 0; i < job.pitch.vector_bytes / kLineBytes; ++i)
      ops::stage_box_3d_if(plane(dst, Rows, i), map.data, i * 8, head, line, bar, lead);
  }

  __device__ void seeds(int index, int token, int rows, ops::SmemAddr bar) const {
    const auto first = job.work.writer * job.args.tokens + token;
    const ops::ByteCount n{static_cast<unsigned>(rows * sizeof(float))};
    ops::stage_bulk_if(job.seed(0, index), job.args.inverse + first, n, bar, lead);
    ops::stage_bulk_if(job.seed(1, index), job.args.dd + first, n, bar, lead);
  }

  __device__ void owners() const {
    if (!job.stripe.targets) return;
    const auto bar = ops::smem_addr(&edges.owner_vectors);
    const int count = job.work.owners;
    const int last = job.args.tokens - job.owned(0);
    const int seeds = job.stripe.query ? count * kRows - (last < kRows ? kRows - last : 0) : 0;
    const unsigned bytes = count * kRows * job.pitch.vector_bytes + 2 * seeds * sizeof(float);
    ops::mbar_expect_bytes_if(bar, {bytes}, lead);
#pragma unroll 1
    for (int n = 0; n < count; ++n) {
      const int token = job.owned(n);
      vectors<kRows>(job.origin + job.pitch.owner(n),
                     job.stripe.query ? job.args.owner_dy : job.args.owner_v, token, bar);
      if (job.stripe.query) this->seeds(n, token, !n && last < kRows ? last : kRows, bar);
    }
  }

  __device__ void digits(int panel, int term, resource::Ring ring) const {
    const bool read = !job.stripe.query;
    const auto& route = read ? job.args.read : job.args.write;
    const auto& slot = edges.route[ring.stage()];
    const auto base = job.route(ring.stage());
    const auto bar = ops::smem_addr(&slot.raw);
    const int first = job.plane(term, read) * job.args.tokens + job.start + panel * kPanel;
    constexpr unsigned kScales = kPanel * sizeof(float);
    slot.converted.reserve(ring.parity());
    ops::mbar_expect_bytes_if(bar, {job.args.digits * kPanel + kDepth * kScales}, lead);
#pragma unroll
    for (int l = 0; l < kDepth; ++l) {
      const auto& spec = job.family.levels[l];
      const auto to = base + spec.raw;
      const bool small = Widest == Layout::kBlockDigits || spec.width == Layout::kBlockDigits;
      const auto* in = route.digits[l] + static_cast<std::int64_t>(first) * Layout::kBlockDigits;
      ops::stage_bulk_if(to, in, {kPanel * Layout::kBlockDigits}, bar, lead && small);
      if constexpr (Widest > Layout::kBlockDigits)
        ops::stage_box_3d_if(to, route.map[l].data, 0, first, 0, bar, lead && !small);
      if constexpr (Widest > Layout::kLineBytes) {
        if (spec.panels > 1)
          ops::stage_box_3d_if(to + kPanel * Layout::kLineBytes, route.map[l].data,
                               Layout::kLineBytes, first, 0, bar, lead);
      }
      ops::stage_bulk_if(job.scalar<kDepth>(ring.stage(), l), route.scales[l] + first, {kScales},
                         bar, lead);
    }
  }

  __device__ void run() const {
    owners();
    resource::Ring vector{}, row{};
#pragma unroll 1
    for (int p = job.work.begin; p < job.work.end; ++p) {
      const auto& edge = edges.vectors[vector.stage()];
      edge.reserve(vector.parity());
      const auto bar = ops::smem_addr(&edge.ready);
      const bool q = job.stripe.query;
      const int token = job.start + p * kPanel;
      const unsigned bytes = kPanel * job.pitch.vector_bytes + (q ? 0 : 2 * kPanel * sizeof(float));
      ops::mbar_expect_bytes_if(bar, {bytes}, lead);
      vectors<kPanel>(job.vector(vector.stage()), q ? job.args.stream_v : job.args.stream_dy, token,
                      bar);
      if (!q) seeds(vector.stage(), token, kPanel, bar);
#pragma unroll 1
      for (int t = 0; t < job.copies(); ++t) {
        digits(p, t, row);
        row.advance(job.pitch.stages);
      }
      vector.advance(job.stripe.depth);
    }
  }
};

__device__ __forceinline__ uint4 expand(unsigned x, unsigned y) {
  const uint2 a = ops::scaled_byte_pairs(x), b = ops::scaled_byte_pairs(y);
  return {a.x, a.y, b.x, b.y};
}

template <int kDepth, bool Narrow>
struct Convert {
  const Walk& job;
  Handoffs& edges;
  int lane;

  //: A batch stays within one swizzle span. Each lane expands all its own lines.
  template <int kLines>
  __device__ void batch(ops::SmemAddr base, const Level& spec, unsigned line) const {
    const auto from = Narrow ? spec.raw + lane * kLineBytes : spec.line(lane, line * kLineBytes);
    uint4 raw[kLines];
#pragma unroll
    for (int j = 0; j < kLines; ++j) raw[j] = ops::load_shared_v4(base + (from ^ (j * kLineBytes)));
#pragma unroll
    for (int j = 0; j < kLines; ++j) {
      const auto to = plane(base + spec.wide, kPanel, 2 * (line + j)) + lane * kLineBytes;
      ops::store_shared_vec16(to, expand(raw[j].x, raw[j].y));
      ops::store_shared_vec16(to + kPanel * kLineBytes, expand(raw[j].z, raw[j].w));
    }
  }

  __device__ void run() const {
    resource::Ring ring{};
    static_assert(kPanel == ops::kBallotLanes);
    const int row = lane;
    const int fills = (job.work.end - job.work.begin) * job.copies();
#pragma unroll 1
    for (int i = 0; i < fills; ++i) {
      const unsigned stage = ring.stage();
      auto& slot = edges.route[stage];
      ops::mbar_wait_suspended(ops::smem_addr(&slot.raw), ring.parity());
      float product = 1.f;
      const auto base = job.route(stage);
#pragma unroll
      for (int l = 0; l < kDepth; ++l) {
        const auto& spec = job.family.levels[l];
        const float scale =
            ops::load_shared_f32(job.scalar<kDepth>(stage, l) + row * sizeof(float));
        product *= scale * (64.f / 255.f);
        if (job.target<Narrow>(l)) {
          constexpr unsigned kLines = 4;
          const unsigned lines = spec.width / kLineBytes;
          if (Narrow || lines == 1)
            batch<1>(base, spec, 0);
          else if (lines < kLines)
            batch<2>(base, spec, 0);
          else {
#pragma unroll 1
            for (unsigned line = 0; line < lines; line += kLines) batch<kLines>(base, spec, line);
          }
        }
      }
      ops::store_shared_f32(job.scalar<kDepth>(stage, kDepth) + row * sizeof(float), product);
      ops::async_fence();
      signal(slot.converted.ready, lane == 0);
      ring.advance(job.pitch.stages);
    }
  }
};

}  // namespace fsla::intra_backward::blackwell
