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

  //: The two physical teams own the ports, independent of the number of
  //: streams. Fill as many complete raw generations as the region holds.
  FSLA_ROUTE_FN static constexpr unsigned stages(unsigned pitch, unsigned region) {
    const auto room = region / CarryBlock::kReadTeams;
    return pitch * 6 <= room   ? 6
           : pitch * 5 <= room ? 5
           : pitch * 4 <= room ? 4
           : pitch * 3 <= room ? 3
                               : 2;
  }

  FSLA_ROUTE_FN constexpr unsigned read_stages() const {
    return stages(read_pitch, CarryBlock::kRequiredBytes - CarryBlock::kOperandBase);
  }

  FSLA_ROUTE_FN constexpr unsigned bytes() const {
    const unsigned read = read_stages() * read_pitch;
    const unsigned fold = 2 * panel_bytes;
    return CarryBlock::kOperandBase + CarryBlock::kReadTeams * (fold > read ? fold : read);
  }

  FSLA_ROUTE_FN static constexpr unsigned landing(unsigned team, unsigned rank, unsigned pitch,
                                                  unsigned depth) {
    return (team * CarryBlock::kStreamWarps + rank) * depth * (pitch / CarryBlock::kStreamWarps);
  }
};

//: One record for each (batch, write head), in the same order as the mask planes.
struct alignas(128) CarryPlan {
  std::uint16_t fold_box[kCarryMaxLevels], read_box[kCarryMaxLevels];
  CarryTraversal fold, read;
  unsigned group;
  alignas(16) CarryRoute route;

  FSLA_ROUTE_FN constexpr unsigned enclosing(unsigned i) const {
    return fold_box[i] < read_box[i] ? read_box[i] : fold_box[i];
  }
};

//: FIXED by the private plan ABI, also read by the range oracle.
static_assert(offsetof(CarryPlan, fold) == 16 && offsetof(CarryPlan, read) == 28
              && offsetof(CarryPlan, group) == 40 && offsetof(CarryPlan, route) == 48
              && sizeof(CarryPlan) == 128);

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
  FSLA_ROUTE_FN static constexpr CarryProjection of(unsigned ordered, unsigned span) {
    CarryProjection out{};
    for (int i = 0; i < Depth; ++i) {
      const unsigned bits = (ordered >> (8 * i)) & 255;
      const unsigned e = 1u << bits;
      const unsigned width = span < e ? span : e;
      out.pitch += width < 32 ? 32 : width;
      out.words += (width + 3) / 4;
      span = ((span - 1) >> bits) + 1;
    }
    return out;
  }
};

//: The lowest digit is contiguous. Split the leading bytes or divide the outside tuples.
//: A contiguous half-range partitions slow axes before faster ones.
FSLA_ROUTE_FN constexpr unsigned fold_split(unsigned span) { return span < 16 ? 8 : span / 2; }

//: The two scans and forward use the same packet and destination geometry.
template <int Depth, unsigned Share = CarryBlock::kQuarter>
FSLA_ROUTE_FN constexpr CarryRoute deposit_route(unsigned v, unsigned fold, unsigned read) {
  using Shape = CarryShapeLayout<Share>;
  //: Each ordered byte is the log extent of one axis, fastest first.
  unsigned f = 1, r = 1;
  for (int i = 0; i < Depth; ++i) {
    f <<= (fold >> (8 * i)) & 255;
    r <<= (read >> (8 * i)) & 255;
  }
  //: Keep at most 64 leaves per rank and 32 per expanding lane.
  const unsigned n = f < 2 * Share ? f : 2 * Share;
  constexpr unsigned banks = Shape::kBanks;
  //: A fourth interval exists only past the first three full intervals.
  const unsigned workers = v > (CarryBlock::kSchedulers - 1) * banks * n
                               ? CarryBlock::kSchedulers
                               : CarryBlock::kSchedulers / 2;
  const unsigned part = n * banks / CarryBlock::kStreamWarps;
  const unsigned span = part < 8 ? 8 : part;
  //: At N128 each of two banks fills one half of the 8 KiB panel.
  //: Smaller fragments keep the padded rows required by the mass selector.
  const unsigned panel = n == CarryBlock::kMaxFragment ? 32 * banks * n : 128 * n;
  const unsigned fold_bytes = 64 * CarryProjection::of<Depth>(fold, span).pitch;
  const unsigned split = fold_split(span);
  return {v, f, r, n, workers, split, 0, banks, panel, fold_bytes, 0, 0};
}

//: Select the widest register-fitting band with room for both double-buffered read teams.
template <int Depth, unsigned Share = CarryBlock::kQuarter>
FSLA_ROUTE_FN constexpr CarryRoute carry_route(unsigned v, unsigned fold, unsigned read) {
  using Shape = CarryShapeLayout<Share>;
  auto result = deposit_route<Depth, Share>(v, fold, read);
  const auto r = result.read;
  //: FIXED by the seven-bit leading width mask in the packed digit layout.
  constexpr unsigned kMaxBand = 128;
  const unsigned max_band = r < kMaxBand ? r : kMaxBand;
  for (unsigned band = max_band; band >= 16; band /= 2) {
    const auto width = CarryProjection::of<Depth>(read, band);
    if (width.words > CarryBlock::kProjectionWords) continue;
    constexpr auto read_rows = CarryBlock::kStreamWarps * Shape::kReadWarp;
    const unsigned raw = read_rows * width.pitch;
    const unsigned rp = raw < 4096 ? 4096 : raw;
    result.band = band;
    result.read_pitch = rp;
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

  constexpr std::int64_t workspace(std::int64_t writers, std::int64_t tokens) const {
    if (writers <= 0 || tokens <= 0 || tokens > std::numeric_limits<std::int32_t>::max()) return 0;
    const std::int64_t per_writer = sizeof(CarryPlan) + mask_bytes(tokens);
    if (writers > std::numeric_limits<std::int64_t>::max() / per_writer) return 0;
    return writers * per_writer;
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
