// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// One completed owner quarter per warp. Only the last warp-local exchange changes lanes.
#pragma once

#include "intra_backward/blackwell/owner.cuh"

namespace fsla::intra_backward::blackwell {

template <class Bt, int kDepth>
struct Drain {
  static constexpr int kRowsPerWarp = ops::kBallotLanes;
  static constexpr int kVector = kLineBytes / sizeof(float);
  static constexpr int kBanks = kRowsPerWarp / kVector;
  static_assert(layout::kDrain == kDrainWarps * kRowsPerWarp * kBanks * kLineBytes);

  struct Destination {
    float* data;
    const std::int32_t* mask;
    unsigned stride;
    int logical;
  };

  template <int kColumns>
  struct Prior {
    static constexpr int kChunks = kColumns / kVector;
    uint4 support, vectors[kChunks];

    //: Rotate the low three row bits so eight adjacent lanes span the banks on both sides.
    __host__ __device__ static constexpr int slot(int row, int chunk) {
      constexpr int kGroup = kBanks / kChunks;
      const int turn = row % kGroup * kChunks + row % kBanks / kGroup;
      return row * kBanks + (chunk ^ turn);
    }

    __host__ __device__ static constexpr int row(int lane, int i) {
      return lane / kChunks + i * (kRowsPerWarp / kChunks);
    }

    __device__ static float* out(Destination dst, int digit, int r, int rows) {
      return dst.data + std::int64_t{r < rows ? r : 0} * dst.stride + digit;
    }

    __device__ void load(Destination dst, int digit, int lane, int rows) {
      support = dst.mask ? ops::load_vec16(dst.mask + digit) : uint4{~0u, ~0u, ~0u, ~0u};
#pragma unroll
      for (int i = 0; i < kChunks; ++i) {
        const int r = row(lane, i);
        vectors[i] = ops::load_global_vector_if(out(dst, digit, r, rows), r < rows);
      }
    }
  };

  template <int kColumns>
  __device__ static void publish(ops::TensorAddress src, ops::SmemAddr scratch, Destination dst,
                                 int offset, int lane, int rows, float weight,
                                 const Prior<kColumns>& prior) {
    constexpr int kChunks = kColumns / kVector;
    using Pack = Prior<kColumns>;
    auto address = [&](int row, int chunk) {
      return scratch + Pack::slot(row, chunk) * kLineBytes;
    };
    const int chunk = lane % kChunks;
    const int digit = offset + chunk * kVector;
    const auto words = [&] {
      if constexpr (kColumns == 16)
        return ops::read_tensor_run(src);
      else
        return ops::read_tensor_octet(src);
    }();
    ops::tensor_reads_done();
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      const auto* x = words.values + i * kVector;
      ops::store_shared_vec16(address(lane, i),
                              {__float_as_uint(x[0] * weight), __float_as_uint(x[1] * weight),
                               __float_as_uint(x[2] * weight), __float_as_uint(x[3] * weight)});
    }
    ops::warp_sync();

    const auto bits = prior.support;
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      const int row = Pack::row(lane, i);
      auto* out = Pack::out(dst, digit, row, rows);
      const auto old = prior.vectors[i];
      const auto term = ops::load_shared_v4(address(row, chunk));
      auto add = [&](int d, unsigned mask, unsigned before, unsigned delta) {
        return digit + d < dst.logical && (mask & (1u << row))
                   ? __float_as_uint(__uint_as_float(before) + __uint_as_float(delta))
                   : before;
      };
      ops::store_global_u128_if(out,
                                {add(0, bits.x, old.x, term.x), add(1, bits.y, old.y, term.y),
                                 add(2, bits.z, old.z, term.z), add(3, bits.w, old.w, term.w)},
                                row < rows);
    }
    ops::warp_sync();
  }

  __device__ void drain(const Walk& job, int quarter, int lane) const {
    using Tiles = typename Storage<Bt>::Tiles;
    const auto scratch =
        ops::smem_addr(Tiles::template get<DrainRows>()) + quarter * (layout::kDrain / kDrainWarps);
    const auto& a = job.args;
    const auto& s = job.stripe;
    const int writer = job.work.writer;
#pragma unroll 1
    for (int n = 0; n < job.work.owners; ++n) {
      const int first = job.owned(n) + quarter * kRowsPerWarp;
      const int rows = a.logical - first;
      if (rows <= 0) continue;
      auto src = lane_column(job.tensor, quarter, job.column(n));
#pragma unroll 1
      for (int t = 0; t < (s.query ? s.terms : 1); ++t) {
        const auto token = job.plane(t, s.query) * a.tokens + first;
        const auto& route = s.query ? a.read : a.write;
        float scales[kDepth];
#pragma unroll
        for (int i = 0; i < kDepth; ++i)
          scales[i] = lane < rows ? route.scales[i][token + lane] * (64.f / 255.f) : 0.f;
#pragma unroll 1
        for (int j = 0; j < s.targets + s.value; ++j) {
          const bool value = j == s.targets;
          const int l = s.level + j;
          float weight = 1.f;
#pragma unroll
          for (int i = 0; i < kDepth; ++i)
            if (value || i != l) weight *= scales[i];
          Destination dst;
          int width;
          if (value) {
            width = a.channels;
            const auto batch = a.heads.quotient(writer);
            const auto head = writer - batch * a.heads.size;
            const auto row = (batch * a.tokens + first) * a.heads.size + head;
            dst = {a.d_values + std::int64_t{row} * width, nullptr, a.heads.size * width, width};
          } else {
            width = job.family.levels[l].width;
            const int term = s.query ? job.work.first_term + t : a.terms;
            const auto* mask = a.masks[term * Layout::kMaxLevels + l];
            const auto group = (writer * a.tokens + first) / kRowsPerWarp;
            dst = {(s.query ? a.d_read[l] : a.d_write[l]) + std::int64_t{token} * width,
                   mask ? mask + std::int64_t{group} * width : nullptr,
                   static_cast<unsigned>(width), a.widths[l]};
          }

          int d = 0;
          if (width >= 16) {
            Prior<16> prior;
            const int digit = lane % Prior<16>::kChunks * kVector;
            prior.load(dst, digit, lane, rows);
#pragma unroll 1
            for (;;) {
              publish<16>(src + d, scratch, dst, d, lane, rows, weight, prior);
              d += 16;
              if (d + 16 > width) break;
              prior.load(dst, digit + d, lane, rows);
            }
          }
          if (d < width) {
            Prior<8> tail;
            tail.load(dst, d + lane % Prior<8>::kChunks * kVector, lane, rows);
            publish<8>(src + d, scratch, dst, d, lane, rows, weight, tail);
          }
          src = src + width;
        }
      }
    }
    ops::before_tensor_handoff();
  }
};
}  // namespace fsla::intra_backward::blackwell
