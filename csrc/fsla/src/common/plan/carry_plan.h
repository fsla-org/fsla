// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The private plan and its allocation bound (docs/specs/kernels/carry_plan/blackwell.md).
#pragma once

#include <cstdint>
#include <cstddef>
#include <limits>

#include "plan/carry_layout.h"

namespace fsla::plan {

//: FIXED by the read term limit
inline constexpr int kMaxReadTerms = 16;
inline constexpr int kCarryMaxLevels = CarryLayout::kMaxLevels;

struct CarryTraversal {
  std::uint16_t extent[kCarryMaxLevels];
  std::uint8_t order[kCarryMaxLevels];
  int lines;
};

//: The planner publishes this once. All offsets count bytes from the same arena.
struct CarryRoute {
  unsigned code, fold_pitch, read_pitch, a, b, fold_raw, read_raw, end;
#if defined(__CUDACC__)
#define FSLA_ROUTE_FN __host__ __device__
#else
#define FSLA_ROUTE_FN
#endif
  FSLA_ROUTE_FN constexpr unsigned fragment() const { return 16u << (code & 3); }

  FSLA_ROUTE_FN constexpr unsigned fold() const { return 16u << ((code >> 2) & 7); }

  FSLA_ROUTE_FN constexpr unsigned read() const { return 16u << ((code >> 5) & 7); }

  FSLA_ROUTE_FN constexpr unsigned band() const { return 16u << ((code >> 8) & 7); }

  FSLA_ROUTE_FN constexpr unsigned group() const { return 1u << ((code >> 11) & 3); }

  FSLA_ROUTE_FN constexpr unsigned fold_depth() const { return 2u << ((code >> 13) & 3); }

  FSLA_ROUTE_FN constexpr unsigned read_depth() const { return 2u << ((code >> 15) & 3); }

  FSLA_ROUTE_FN constexpr unsigned lines() const { return 1u << ((code >> 17) & 3); }

  FSLA_ROUTE_FN constexpr unsigned volume() const { return 16u << ((code >> 19) & 7); }

  FSLA_ROUTE_FN static constexpr unsigned read_width(unsigned extent, unsigned shift,
                                                     unsigned band) {
    const unsigned available = band >> shift;
    const unsigned covered = extent < available ? extent : available;
    return covered < 16 ? 16 : covered;
  }
};

//: Each range base counts digits. Multiply by the number of write batch-heads and token words
//: for its word offset from the end of the record.
struct alignas(128) CarryPlan {
  std::uint16_t box[kCarryMaxLevels];
  CarryTraversal fold, read;
  CarryRings rings;
  std::uint32_t range_base[kMaxReadTerms + 1][kCarryMaxLevels];
  //: The cluster box holds its CTAs' fold boxes and, cut the read side's way, their read boxes.
  std::uint16_t cluster[kCarryMaxLevels];
  std::uint16_t read_box[kCarryMaxLevels];
  alignas(16) CarryRoute route;
};

//: FIXED by the shared prefill plan record ABI.
static_assert(offsetof(CarryPlan, route) == 352 && sizeof(CarryPlan) == 384);

//: First fit two landings on each side. Halve only the physical read band.
//: Fund two A teams, then double whole rings in alternating priority order.
template <int Depth, int Share>
FSLA_ROUTE_FN constexpr CarryRoute carry_route(const CarryPlan& p, unsigned capacity) {
  constexpr CarryPair pair{Share};
  const auto log = [](unsigned x) {
    unsigned result = 0;
    while (x > 1) {
      x >>= 1;
      ++result;
    }
    return result;
  };

  unsigned volume = 1, fold = 1, read = 1;
  for (int i = 0; i < Depth; ++i) {
    volume *= p.box[i];
    fold *= p.fold.extent[i];
    read *= p.read.extent[i];
  }

  const unsigned n = pair.fragment(fold), steps = pair.steps(n);
  const unsigned lead = p.fold.extent[p.fold.order[0]];
  unsigned lines = (lead < n / 2 ? lead : n / 2) / 16;
  unsigned columns = 0, stride = 1;
  for (int i = 0; i < Depth; ++i) {
    const unsigned e = p.fold.extent[p.fold.order[i]], bit = (n / 2) >> log(stride);
    const unsigned width = bit >= 16 && bit < e ? e / 2 : e;
    columns += width < 32 ? 32 : width;
    stride *= e;
  }
  const unsigned fs = (fold == n ? 64 : 32) * columns;
  const unsigned a = CarryPair::kPrefixBytes + volume * (pair.read_n() + CarryPair::kOctet);
  const unsigned base = a + 2 * steps * 32 * n + 2 * fs;

  unsigned band = read, rs = 0;
  for (;;) {
    unsigned at = 0;
    rs = 0;
    for (int i = 0; i < Depth; ++i) {
      const unsigned e = p.read.extent[p.read.order[i]];
      const unsigned width = CarryRoute::read_width(e, at, band);
      rs += 64 * (width < 32 ? 32 : width);
      at += log(e);
    }
    if (base + 4096 + 2 * rs <= capacity) break;
    if (band <= 32) return {};
    band /= 2;
  }

  unsigned group = band < 64 ? band / 16 : 4;
  while (base + group * 4096 + 2 * rs > capacity) group /= 2;
  unsigned fd = 2, rd = 2, used = base + group * 4096 + 2 * rs;
  constexpr unsigned read_max = Depth == 1 ? 8 : Depth == 2 ? 4 : 2;
  const unsigned fold_max = fold > n && Depth > 2 ? 4 : 8;
  for (int k = 0; k < 2; ++k) {
    if (fd < fold_max && used + fd * fs <= capacity) {
      used += fd * fs;
      fd *= 2;
    }
    if (rd < read_max && used + rd * rs <= capacity) {
      used += rd * rs;
      rd *= 2;
    }
  }

  const unsigned code = log(n / 16) | log(fold / 16) << 2 | log(read / 16) << 5
                        | log(band / 16) << 8 | log(group) << 11 | log(fd / 2) << 13
                        | log(rd / 2) << 15 | log(lines) << 17 | log(volume / 16) << 19;
  const unsigned b = a + 4096 * group, raw = b + 2 * steps * 32 * n;
  return {code, fs, rs, a, b, raw, raw + fd * fs, used};
}

#undef FSLA_ROUTE_FN

struct CarryShape {
  std::int64_t levels, digits, masked_digits, read_terms;

  constexpr std::int64_t mask_bytes(std::int64_t tokens) const {
    return masked_digits * ((tokens + 31) / 32) * sizeof(std::uint32_t);
  }

  constexpr std::int64_t workspace(std::int64_t heads, std::int64_t tokens) const {
    const std::int64_t record = sizeof(CarryPlan);
    const auto masks = mask_bytes(tokens);
    if (masks && heads > (std::numeric_limits<std::int64_t>::max() - record) / masks) return 0;
    return record + masks * heads;
  }
};

//: The shape at the public boundary, before any byte products. An empty result refuses the call.
template <class Widths, class Masks>
constexpr CarryShape carry_shape(const Widths& widths, const Masks& masked,
                                 std::int64_t batch_terms, std::int64_t writers) {
  if (!widths.size() || widths.size() > kCarryMaxLevels || masked.size() != 2 || writers < 1
      || batch_terms < writers || batch_terms % writers || batch_terms / writers > kMaxReadTerms)
    return {};
  const auto levels = static_cast<std::int64_t>(widths.size());
  for (auto bits : masked)
    if (bits < 0 || bits >= (1 << levels)) return {};
  CarryShape out{levels, 0, 0, batch_terms / writers};
  for (int i = 0; i < levels; ++i) {
    const auto width = widths[i];
    if (width < CarryLayout::kUnit || width > CarryLayout::kMaxDigitLines * CarryLayout::kUnit
        || (width & (width - 1)))
      return {};
    out.digits += width;
    if (masked[0] & (1 << i)) out.masked_digits += out.read_terms * width;
    if (masked[1] & (1 << i)) out.masked_digits += width;
  }
  return out;
}

}  // namespace fsla::plan
