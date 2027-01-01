// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Host checks for coefficient arithmetic, output ownership and grid placement.
#include <algorithm>
#include <cstdio>
#include <limits>
#include <vector>

#include "common/hardware.cuh"
#include "intra_backward/blackwell/coefficient.cuh"
#include "intra_backward/blackwell/retire.cuh"
#include "plan/intra_backward_layout.h"

namespace device = fsla::intra_backward::blackwell;
namespace bw = fsla::plan::intra_backward;
using Build = fsla::arch::BuildTag<fsla::arch::Build{fsla::arch::kBuiltCc[0]}>;

namespace {

constexpr auto kLimit = Build::kTraits.caps.smem_per_cta_optin;
constexpr int kWindow = 4 * fsla::plan::CarryLayout::kPage;
constexpr int kSms = 148;

bool positions(const bw::Shape& shape, const bw::Stripe& stripe, int owners) {
  using S = device::Storage<Build>;
  const auto p = shape.placement(stripe, owners);
  const int size = shape.shared(stripe, owners);
  if (S::reservation(size) + S::Tiles::kOwnBytes > size
      || p.scale_offset != p.stages * p.route_bytes
      || p.seed_offset != p.scale_offset + p.stages * 32 * (shape.levels + 1) * 4
      || p.owner_offset < p.seed_offset + (stripe.query ? 128 * owners : stripe.depth * 32) * 8
      || p.stream_offset != p.owner_offset + (stripe.targets ? owners * 128 * p.vector_bytes : 0)
      || p.stream(stripe.depth) != p.bytes)
    return false;
  int raw = 0, wide = 0;
  const bool narrow = shape.digits(0, shape.levels) == shape.levels * 16;
  if (narrow
      && (stripe.level || stripe.targets != shape.levels || stripe.swapped
          || stripe.value == stripe.query))
    return false;
  for (int subset = 0; subset < 2; ++subset) {
    for (int i = 0; i < shape.levels; ++i) {
      auto l = device::level(shape, stripe, i);
      if ((l.width == 16) != subset) continue;
      if (l.raw != raw || l.span * l.panels != l.width || (l.span > 16 && raw % 1024)) return false;
      raw += 32 * l.width;
    }
  }
  wide = (raw + 1023) / 1024 * 1024;
  for (int i = 0; i < shape.levels; ++i) {
    if (!narrow && (i < stripe.level || i >= stripe.level + stripe.targets)) continue;
    const auto l = device::level(shape, stripe, i);
    if (l.wide != wide) return false;
    wide += 64 * l.width;
  }
  return wide == p.route_bytes;
}

//: Decode the tensor instruction's interleaved MN coordinates independently of the converter.
bool derivative_planes() {
  for (int width = 8; width <= 256; width += 8) {
    for (int half = 0; half < 2; ++half) {
      constexpr int kBase = 1024;
      const auto bits = device::derivative(kBase, half).value;
      const auto start = bits & 0x3fff;
      const auto leading = (bits >> 16) & 0x3fff;
      const auto stride = (bits >> 32) & 0x3fff;
      if (bits >> 61) return false;
      for (int k = 0; k < 16; ++k)
        for (int n = 0; n < width; ++n) {
          const auto line = start + (n / 8) * stride + (k / 8) * leading + (k % 8);
          const auto addr = 16 * line + 2 * (n % 8);
          const auto expected =
              device::plane(kBase, 32, n / 8) + 16 * (half * 16 + k) + 2 * (n % 8);
          if (addr != expected) return false;
        }
    }
  }
  return true;
}

template <int Columns>
bool drain_round_trip() {
  using Pack = device::Drain<Build, 1>::Prior<Columns>;
  int tile[32 * 8]{};
  for (int chunk = 0; chunk < Columns / 4; ++chunk) {
    unsigned banks = 0;
    for (int lane = 0; lane < 32; ++lane) {
      const int slot = Pack::slot(lane, chunk);
      if (slot < 0 || slot >= 32 * 8 || tile[slot]) return false;
      tile[slot] = 1 + lane * Columns + 4 * chunk;
      banks |= 1u << (slot % 8);
      if (lane % 8 == 7) {
        if (banks != 255) return false;
        banks = 0;
      }
    }
  }

  for (int i = 0; i < Columns / 4; ++i) {
    unsigned banks = 0;
    for (int lane = 0; lane < 32; ++lane) {
      const int row = Pack::row(lane, i);
      if (row < 0 || row >= 32) return false;
      const int slot = Pack::slot(row, lane % (Columns / 4));
      if (tile[slot] != 1 + 4 * (32 * i + lane)) return false;
      banks |= 1u << (slot % 8);
      if (lane % 8 == 7) {
        if (banks != 255) return false;
        banks = 0;
      }
    }
  }
  return true;
}

bool swizzles() {
  if (!drain_round_trip<8>() || !drain_round_trip<16>()) return false;
  for (unsigned w : {16u, 32u, 64u, 128u, 256u}) {
    const unsigned span = std::min(128u, w);
    const device::Level level{w, 0, 0, w / span, span};
    for (unsigned col = 0; col < w; col += 16) {
      for (int first = 0; first < 32; first += 8) {
        unsigned banks = 0;
        for (int row = first; row < first + 8; ++row) {
          const auto at = level.line(row, col);
          const auto batch = col / 64 * 64;
          if (at != (level.line(row, batch) ^ (col - batch))) return false;
          const unsigned panel = col / span;
          const unsigned skew = (row / (128 / span)) % (span / 16);
          if (at != panel * 32 * span + row * span + ((col % span) ^ (16 * skew))) return false;
          banks |= 1u << (at / 16 % 8);
        }
        if (banks != 255) return false;
      }
    }
  }
  return true;
}

bool resources(const bw::Shape& shape, const bw::Grid& grid) {
  if (!grid.ctas || grid.shared > kLimit || grid.families > bw::kFamilies) return false;
  int read[bw::kTerms][bw::Layout::kMaxLevels]{}, write[bw::Layout::kMaxLevels]{}, value = 0;
  int total = 0;
  for (int j = 0; j < grid.families; ++j) {
    const auto& s = grid.stripes[j];
    if (s.query != (j < grid.queries) || (s.value && s.query)) return false;
    int output = s.value ? shape.channels : 0;
    int slices = 0;
    for (int i = 0; i < shape.levels; ++i) {
      const bool target = i >= s.level && i < s.level + s.targets;
      const bool needed = s.value || s.targets > 1 || !target;
      if (s.gram(i) != needed) return false;
      if (needed) slices += (shape.widths[i] + 31) / 32;
      if (target) {
        output += shape.widths[i];
        if (s.query) {
          for (int g = s.term; g < s.term + s.terms * s.repeats; ++g) {
            if (g >= shape.terms) return false;
            ++read[g][i];
          }
        } else {
          if (s.terms != shape.terms || s.repeats != 1) return false;
          ++write[i];
        }
      }
    }
    if (s.value) ++value;
    const int copies = s.query ? s.terms : 1;
    if (s.outputs != output * copies || s.slices != slices * copies || s.depth < 2 || s.depth > 4)
      return false;
    for (const auto* e : {&grid.full, &grid.tail}) {
      if (!e->windows) continue;
      const auto& run = e->runs[j];
      if (run.owners < 1 || run.owners > e->blocks
          || run.jobs != (e->blocks + run.owners - 1) / run.owners * s.repeats)
        return false;
      const int slots = (384 - s.outputs) / 8;
      const int swaps = s.slices > slots ? s.slices - slots + 2 : 0;
      if (s.swapped != swaps || (swaps && (s.targets != 1 || run.owners != 1 || s.value)))
        return false;
      if (run.owners * (s.outputs + 8 * std::min(slots, s.slices)) + 128 > 512) return false;
      if (!positions(shape, s, run.owners) || shape.shared(s, run.owners) > grid.shared)
        return false;
      total += run.jobs * e->replicas;
    }
  }
  for (int l = 0; l < shape.levels; ++l) {
    if (write[l] != 1) return false;
    for (int g = 0; g < shape.terms; ++g)
      if (read[g][l] != 1) return false;
  }
  return value == 1 && total == grid.ctas;
}

bool coverage(const bw::Shape& shape, int tokens, int writers, int sms) {
  const auto grid = bw::fit(shape, tokens, writers, kWindow, sms, kLimit);
  if (!resources(shape, grid)) return false;
  const int rows = (tokens + 127) / 128;
  const int slots = (shape.terms + 1) * shape.levels + 1;
  std::vector<unsigned char> seen(writers * rows * slots);
  const auto divisors = device::Divisors::of(grid);
  for (int id = 0; id < grid.ctas; ++id) {
    const auto w = grid.work(id, divisors);
    if (w.stripe < 0 || w.stripe >= grid.families || w.writer < 0 || w.writer >= writers
        || w.window < 0 || w.window * kWindow >= tokens || w.owners < 1)
      return false;
    const auto& s = grid.stripes[w.stripe];
    const int length = std::min(kWindow, tokens - w.window * kWindow);
    const int panels = (length + 31) / 32;
    if (w.first_term < 0 || w.first_term + s.terms > shape.terms || w.begin < 0 || w.end > panels)
      return false;
    for (int a = 0; a < w.owners; ++a) {
      const int block = w.block + (s.query ? -a : a);
      if (block < 0 || block * 128 >= length) return false;
      for (int p = 0; p < panels; ++p) {
        const bool live = s.query ? p * 32 < (block + 1) * 128 : p * 32 + 32 > block * 128;
        if (live != (p >= w.begin && p < w.end && w.active(p, s.query) > a)) return false;
      }
      const int base = (w.writer * rows + w.window * (kWindow / 128) + block) * slots;
      if (s.value) ++seen[base + slots - 1];
      for (int i = s.level; i < s.level + s.targets; ++i) {
        if (s.query)
          for (int g = w.first_term; g < w.first_term + s.terms; ++g)
            ++seen[base + g * shape.levels + i];
        else
          ++seen[base + shape.terms * shape.levels + i];
      }
    }
  }
  return std::all_of(seen.begin(), seen.end(), [](auto x) { return x == 1; });
}

bool shapes() {
  for (int levels = 1; levels <= 4; ++levels) {
    bw::Shape shape{{}, levels, 1, 8};
    int count = 1;
    for (int i = 0; i < levels; ++i) count *= 5;
    for (int mask = 0; mask < count; ++mask) {
      int code = mask;
      for (int l = 0; l < levels; ++l) {
        shape.widths[l] = 16 << (code % 5);
        code /= 5;
      }
      for (int c = 8; c <= 128; c += 8) {
        shape.channels = c;
        for (int g = 1; g <= 16; ++g) {
          shape.terms = g;
          if (!resources(shape, bw::fit(shape, 4 * kWindow, 4, kWindow, kSms, kLimit)))
            return false;
        }
      }
    }
  }
  return true;
}

//: Compare the device product tree with a separate product per destination.
//: Small dyadic inputs let the host check the FP32 results exactly.
template <int Depth>
bool coefficients() {
  using Term = device::Coefficients<Depth>;
  using Run = typename Term::Run;
  for (int zero = -1; zero <= Depth; ++zero) {
    Run sum{}, expected{};
    for (int t = 0; t < 16; ++t) {
      Run weight{}, scale{};
      Term original;
      for (int j = 0; j < Term::kHalf; ++j) {
        scale.values[j] = (1 + (j + t) % 3) * 0.25f;
        weight.values[j] = scale.values[j] * (j % 5 - 2);
        double score = scale.values[j];
        for (int l = 0; l < Depth; ++l) {
          const float f = l == zero || zero == Depth ? 0.f : (1 + (l + t + j) % 4) * 0.5f;
          original.gram[l].values[j] = f;
          score *= f;
        }
        expected.values[j] += static_cast<float>(score);
      }

      auto both = original, routing = original, value = original;
      Run untouched{}, value_sum = sum;
      both.form(weight, scale, sum, true, true);
      routing.form(weight, scale, untouched, false, true);
      value.form({}, scale, value_sum, true, false);
      for (int i = 0; i < Depth; ++i) {
        Term single;
        int next = 0;
        for (int l = 0; l < Depth; ++l)
          if (l != i) single.gram[next++] = original.gram[l];
        single.single(weight);
        for (int j = 0; j < Term::kHalf; ++j) {
          double ref = weight.values[j];
          for (int l = 0; l < Depth; ++l)
            if (l != i) ref *= original.gram[l].values[j];
          if (both.gram[i].values[j] != ref || routing.gram[i].values[j] != ref
              || single.gram[0].values[j] != ref || sum.values[j] != expected.values[j]
              || value_sum.values[j] != expected.values[j] || untouched.values[j] != 0.f)
            return false;
        }
      }
    }
  }
  return true;
}

bool check() {
  if (!coefficients<1>() || !coefficients<2>() || !coefficients<3>() || !coefficients<4>())
    return false;
  const bw::Shape center{{16, 16, 16, 16}, 4, 4, 64};
  const bw::Shape rows{{16}, 1, 16, 8};
  if (!bw::fit(rows, 65536, 2047, kWindow, kSms, kLimit).ctas
      || bw::fit(rows, 65536, 2048, kWindow, kSms, kLimit).ctas
      || bw::fit(rows, 65535, 2048, kWindow, kSms, kLimit).ctas
      || bw::fit(rows, 65536, 2049, kWindow, kSms, kLimit).ctas)
    return false;
  const auto single = bw::fit(center, kWindow, 4, kWindow, kSms, kLimit);
  const auto grouped = bw::fit(center, 4 * kWindow, 4, kWindow, kSms, kLimit);
  if (single.ctas != 256 || grouped.ctas != 768 || grouped.full.runs[0].owners != 1
      || grouped.full.runs[1].owners != 2 || grouped.shared != 116 * 1024)
    return false;
  if (bw::fit(center, 1, 1, kWindow, 1, 0).ctas
      || bw::fit(center, kWindow, std::numeric_limits<int>::max(), kWindow, 1, kLimit).ctas)
    return false;
  for (const auto& shape : {center, bw::Shape{{16}, 1, 1, 8}, bw::Shape{{16, 128, 32}, 3, 5, 88},
                            bw::Shape{{16, 256, 128}, 3, 1, 64}, bw::Shape{{16, 16}, 2, 16, 8},
                            bw::Shape{{256, 256, 256, 256}, 4, 2, 128}}) {
    for (int end = 1; end <= kWindow; end += 32)
      if (!coverage(shape, kWindow + end, 2, 1)) return false;
    for (int t : {1, 64, 128, 129, 2112, 4095, 4096, 4097, 4160, 8256, 16384})
      if (!coverage(shape, t, 4, kSms)) return false;
  }
  return derivative_planes() && swizzles() && shapes();
}
}  // namespace

int main() {
  if (check()) return 0;
  std::fprintf(stderr, "intra backward coefficient, layout or output ownership check failed\n");
  return 1;
}
