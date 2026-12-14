// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The carry's per-arm allocation and the planner's bounds (docs/guides/blackwell/carry.md).
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define FSLA_CARRY_LAYOUT_FN __host__ __device__
#else
#define FSLA_CARRY_LAYOUT_FN
#endif

namespace fsla::plan {

struct CarrySlot {
  std::uint64_t routing_ready, values_ready, released, header_ready;
  std::uint32_t tile, window, start, count, capacity, routing, values, scales;
};

struct CarryRings {
  int writer_units[2];
  int reader_units;
  int writer_batch;
  int remaining_bytes;
};

//: One shared-memory allocation for every legal execution tile of the arm. The device chooses
//: the actual number of routing lines and units inside the payload region.
struct CarryLayout {
  //: FIXED by the 16-wide reduction step and the token group in a routing line
  static constexpr int kUnit = 16;
  //: FIXED by the header ring in the Blackwell carry layout (docs/guides/blackwell/carry.md)
  static constexpr int kHeaders = 16;
  static constexpr int kHeaderBytes = sizeof(CarrySlot);
  static constexpr int kControlBytes = 8 * 128;
  //: FIXED by the two writer streams and the reader stream
  static constexpr int kStreams = 3;
  static constexpr int kMaxDigitLines = 256 / kUnit;
  //: FIXED by the prefill descriptor schema
  static constexpr int kMaxLevels = 4;
  //: FIXED by the smallest BF16 N increment in a fused mass step
  static constexpr int kDen = 8;
  //: FIXED by the single value slice in a 128-byte BF16 swizzle
  static constexpr int kWide = 64;
  //: FIXED by the state format group
  static constexpr int kNarrow = 32;
  static constexpr int kStateChannels = 512 * kWide;
  //: FIXED by the 64-row reader bank
  static constexpr int kMaxUnits = 64 / kUnit;
  //: FIXED by the overlapping producer and consumer stages
  static constexpr int kMinDepth = 2;

  int levels;
  int share;

  FSLA_CARRY_LAYOUT_FN constexpr int leaves() const { return kStateChannels / share; }

  FSLA_CARRY_LAYOUT_FN constexpr int volume_bits(int total) const {
    int limit = 0;
    for (int n = leaves(); n > 1; n >>= 1) ++limit;
    return total < limit ? total : limit;
  }

  FSLA_CARRY_LAYOUT_FN constexpr int slices(int channels) const {
    return (channels + share - 1) / share;
  }

  FSLA_CARRY_LAYOUT_FN constexpr int image_bytes() const {
    return leaves() / kUnit * (2 * (share + kDen) + 8) * kUnit;
  }

  FSLA_CARRY_LAYOUT_FN constexpr int ones_bytes() const { return kUnit * share * 2; }

  FSLA_CARRY_LAYOUT_FN constexpr int fixed_bytes() const {
    return image_bytes() + ones_bytes() + kControlBytes + kStreams * kHeaders * kHeaderBytes
           + leaves() * static_cast<int>(sizeof(std::uint16_t));
  }

  FSLA_CARRY_LAYOUT_FN constexpr int reader_bytes(int lines) const {
    return kUnit * (lines * kUnit + static_cast<int>(sizeof(std::uint32_t)));
  }

  FSLA_CARRY_LAYOUT_FN constexpr int writer_bytes(int lines) const {
    const int scale_words = levels <= 2 ? levels : kMaxLevels;
    return reader_bytes(lines) + kUnit * (share * 2 + scale_words * 4);
  }

  //: The longest line list has one full 256-digit axis, and one line on each other axis.
  FSLA_CARRY_LAYOUT_FN constexpr int minimum_bytes() const {
    const int lines = kMaxDigitLines + levels - 1;
    return fixed_bytes() + kMinDepth * (2 * writer_bytes(lines) + kMaxUnits * reader_bytes(lines));
  }

  struct Quotient {
    FSLA_CARRY_LAYOUT_FN constexpr int operator()(int numerator, int denominator) const {
      return numerator / denominator;
    }
  };

  //: Equal-coverage order repeats one unit per writer, then enough reader units to catch up.
  template <class Fit = Quotient>
  FSLA_CARRY_LAYOUT_FN constexpr CarryRings partition(int capacity, int write_lines, int read_lines,
                                                      int writers, Fit fit = {}) const {
    const int w = writer_bytes(write_lines);
    const int r = reader_bytes(read_lines);
    const int room = capacity - fixed_bytes();
    const int available = room - kMinDepth * kMaxUnits * r;
    const int cost = kMinDepth * writers * w;
    if (available < cost) return {};
    const int shift = (available >= 2 * cost) + (available >= kMaxUnits * cost);
    const int batch = 1 << shift;
    const int step = kMaxUnits >> shift;
    const int cap = kHeaders * batch;
    const int round = writers * w + step * r;
    const int full = fit(room, round);
    if (full >= cap)
      return {
          {cap, writers == 2 ? cap : 0}, kHeaders * kMaxUnits, batch * kUnit, room - cap * round};

    int left = room - full * round;
    const int first = (left >= w) + (writers == 2 && left >= 2 * w);
    left -= first * w;
    const int more = fit(left, r);
    const int free = kHeaders * kMaxUnits - full * step;
    const int readers = more < free ? more : free;
    left -= readers * r;
    const int extra = first + fit(left, w);
    const int limit = (cap - full) * writers;
    const int used = extra < limit ? extra : limit;
    const int second = writers == 2 ? used >> 1 : 0;
    return {{full + used - second, writers == 2 ? full + second : 0},
            full * step + readers,
            batch * kUnit,
            left - (used - first) * w};
  }
};

namespace carry_layout_proof {

constexpr bool minimum_fits() {
  using L = CarryLayout;
  for (int d = 1; d <= L::kMaxLevels; ++d) {
    const int lines = L::kMaxDigitLines + d - 1;
    for (int share = L::kNarrow; share <= L::kWide; share *= 2) {
      const L layout{d, share};
      const int minimum = layout.minimum_bytes();
      const auto fit = layout.partition(minimum, lines, lines, 2);
      if (fit.writer_batch != L::kUnit || fit.remaining_bytes != 0
          || fit.writer_units[0] != L::kMinDepth || fit.writer_units[1] != L::kMinDepth
          || fit.reader_units != L::kMaxUnits * L::kMinDepth)
        return false;
      if (layout.partition(minimum - 1, lines, lines, 2).writer_batch != 0) return false;
    }
  }
  return true;
}

static_assert(minimum_fits());

constexpr bool balanced() {
  using L = CarryLayout;
  const L layout{2, L::kWide};
  constexpr int remainder = L::kUnit * sizeof(std::uint32_t);
  const int capacity =
      layout.fixed_bytes() + 46 * layout.writer_bytes(2) + 25 * layout.reader_bytes(3) + remainder;
  const auto both = layout.partition(capacity, 2, 3, 2);
  const auto one = layout.partition(capacity, 2, 3, 1);
  return both.writer_units[0] == 23 && both.writer_units[1] == 23 && both.reader_units == 25
         && both.remaining_bytes == remainder && one.writer_units[1] == 0
         && one.writer_units[0] > both.writer_units[0] && one.reader_units > both.reader_units;
}

static_assert(balanced());

}  // namespace carry_layout_proof
}  // namespace fsla::plan

#undef FSLA_CARRY_LAYOUT_FN
