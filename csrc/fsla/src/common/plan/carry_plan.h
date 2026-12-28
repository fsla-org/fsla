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

#if defined(__CUDACC__)
#define FSLA_ROUTE_FN __host__ __device__
#else
#define FSLA_ROUTE_FN
#endif

//: Byte offsets are relative to the beginning of one CTA's shared allocation.
struct CarryRoute {
  unsigned volume, fold, read, fragment;
  unsigned workers, split, band, banks;
  unsigned panel_bytes, fold_pitch, read_pitch, end;

  FSLA_ROUTE_FN constexpr unsigned span() const {
    const unsigned width = fragment * banks / CarryBlock::kStreamWarps;
    return width < 8 ? 8 : width;
  }

  FSLA_ROUTE_FN constexpr bool concurrent() const { return workers < CarryBlock::kSchedulers; }

  FSLA_ROUTE_FN constexpr unsigned reader_first() const {
    return CarryBlock::kSchedulers - workers;
  }

  FSLA_ROUTE_FN constexpr unsigned base(unsigned team) const {
    const unsigned fold_bytes = 2 * panel_bytes + fold_pitch;
    const unsigned stride = fold_bytes > read_pitch ? fold_bytes : read_pitch;
    const unsigned offset =
        team < workers ? team * fold_bytes : workers * fold_bytes + (team - workers) * read_pitch;
    return CarryBlock::kOperandBase + (concurrent() ? offset : team * stride);
  }

  FSLA_ROUTE_FN constexpr bool saves_mass(unsigned team) const {
    return banks == CarryBlock::kStreamWarps && !concurrent()
           && team == CarryBlock::kSchedulers - 1;
  }

  FSLA_ROUTE_FN constexpr unsigned bytes() const {
    constexpr unsigned last = CarryBlock::kSchedulers - 1;
    const unsigned read_end =
        base(last) + read_pitch + (saves_mass(last) ? CarryBlock::kMassBytes : 0);
    const unsigned end = base(CarryBlock::kSchedulers);
    return end > read_end ? end : read_end;
  }

  FSLA_ROUTE_FN constexpr unsigned landing(unsigned team, unsigned rank, bool reading) const {
    const unsigned stride = reading ? read_pitch : fold_pitch;
    return base(team) + (reading ? 0 : 2 * panel_bytes)
           + rank * (stride / CarryBlock::kStreamWarps);
  }
};

//: Each range base counts digits. Multiply by the number of write batch-heads and token words
//: for its word offset from the end of the record.
struct alignas(128) CarryPlan {
  std::uint16_t box[kCarryMaxLevels];
  CarryTraversal fold, read;
  std::uint16_t read_box[kCarryMaxLevels];
  unsigned group;
  std::uint32_t reserved[2];
  std::uint32_t range_base[kMaxReadTerms + 1][kCarryMaxLevels];
  alignas(16) CarryRoute route;

  FSLA_ROUTE_FN constexpr unsigned enclosing(unsigned i) const {
    return box[i] < read_box[i] ? read_box[i] : box[i];
  }
};

//: FIXED by the shared prefill plan record ABI.
static_assert(offsetof(CarryPlan, range_base) == 60 && offsetof(CarryPlan, route) == 336
              && sizeof(CarryPlan) == 384);

//: Extents and tile sizes are positive powers of two.
FSLA_ROUTE_FN constexpr unsigned carry_shift(unsigned extent) {
  unsigned shift = 0;
  while (extent > 1) {
    extent >>= 1;
    ++shift;
  }
  return shift;
}

//: The layout uses the padded pitch. A worker keeps only the projected bytes of a row.
struct CarryProjection {
  unsigned pitch, words;

  template <int Depth>
  FSLA_ROUTE_FN static constexpr CarryProjection of(const CarryTraversal& side, unsigned span) {
    CarryProjection out{};
    for (int i = 0; i < Depth; ++i) {
      const unsigned e = side.extent[side.order[i]];
      const unsigned width = span < e ? span : e;
      out.pitch += width < 32 ? 32 : width;
      out.words += (width + 3) / 4;
      span = ((span - 1) >> carry_shift(e)) + 1;
    }
    return out;
  }
};

//: The lowest digit is contiguous. Split the leading bytes or divide the outside tuples.
//: A contiguous half-range partitions slow axes before faster ones.
FSLA_ROUTE_FN constexpr unsigned fold_split(unsigned span) { return span < 16 ? 8 : span / 2; }

//: Choose the longest register-fitting K band with room for both phases
//: of every private team arena. The read drain reuses one rank's landing.
template <int Depth, unsigned Share = CarryBlock::kQuarter>
FSLA_ROUTE_FN constexpr CarryRoute carry_route(const CarryPlan& p) {
  using Shape = CarryShapeLayout<Share>;
  unsigned v = 1, f = 1, r = 1;
  for (int i = 0; i < Depth; ++i) {
    v *= p.box[i];
    f *= p.fold.extent[i];
    r *= p.read.extent[i];
  }
  //: Keep at most 64 leaves per rank and 32 per expanding lane.
  const unsigned n = f < 2 * Share ? f : 2 * Share;
  constexpr unsigned banks = Shape::kBanks;
  const unsigned intervals = ((v - 1) >> (carry_shift(banks) + carry_shift(n))) + 1;
  const unsigned workers =
      intervals < CarryBlock::kSchedulers ? CarryBlock::kSchedulers / 2 : CarryBlock::kSchedulers;
  const unsigned part = n * banks / CarryBlock::kStreamWarps;
  const unsigned span = part < 8 ? 8 : part;
  //: At N128 each of two banks fills one half of the 8 KiB panel.
  //: Smaller fragments keep the padded rows required by the mass selector.
  const unsigned panel = n == CarryBlock::kMaxFragment ? 32 * banks * n : 128 * n;
  const unsigned fold_bytes = 64 * CarryProjection::of<Depth>(p.fold, span).pitch;
  const unsigned split = fold_split(span);
  //: FIXED by the seven-bit leading width mask in the packed digit layout.
  constexpr unsigned kMaxBand = 128;
  const unsigned max_band = r < kMaxBand ? r : kMaxBand;
  for (unsigned band = max_band; band >= 16; band /= 2) {
    const auto width = CarryProjection::of<Depth>(p.read, band);
    if (width.words > CarryBlock::kProjectionWords) continue;
    constexpr auto read_rows = CarryBlock::kStreamWarps * Shape::kReadWarp;
    const unsigned raw = read_rows * width.pitch;
    const unsigned rp = raw < 4096 ? 4096 : raw;
    CarryRoute result{v, f, r, n, workers, split, band, banks, panel, fold_bytes, rp, 0};
    result.end = result.bytes();
    if (result.end <= CarryBlock::kRequiredBytes) return result;
  }
  return {};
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
