// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Host checks of team storage, mask routing and published read programs.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "carry/blackwell/fold.cuh"
#include "carry/blackwell/image.cuh"
#include "carry/blackwell/read_worker.cuh"
#include "carry/blackwell/fold_worker.cuh"
#include "carry/blackwell/mask_supply.cuh"
#include "carry/blackwell/schedule.cuh"
#include "plan/carry_plan.h"

namespace {
using fsla::plan::CarryBlock;
using fsla::plan::CarryPlan;

//: An extent followed by another active axis consumes the entire topology
//: width. Only the final prefix axis can have further boxes above its tile.
template <int Depth>
unsigned topology_width(const CarryPlan& plan, unsigned level) {
  const auto span = plan.enclosing(level);
  if (plan.group > 1) {
    for (const auto* side : {&plan.fold, &plan.read}) {
      for (int i = 1; i < Depth; ++i) {
        if (side->order[i - 1] == level && side->extent[side->order[i]] > 1) return span;
      }
    }
  }
  return std::max(16u, std::min(256u, span * 2));
}

//: Walk actual register and tensor-map coordinates against a mixed-radix decoder.
template <int Depth, bool Read>
bool projections(const CarryPlan& plan, unsigned volume, unsigned tile, unsigned span) {
  namespace carry = fsla::carry::blackwell;
  const auto& side = Read ? plan.read : plan.fold;
  constexpr unsigned rows = Read ? 32 : 16;
  carry::ScheduleInputs args{};
  args.record = &plan;
  const auto* extents = Read ? plan.read_box : plan.box;
  unsigned blocks = plan.group;
  for (int i = 0; i < Depth; ++i) {
    args.widths[i] = topology_width<Depth>(plan, i);
    blocks *= args.widths[i] / plan.enclosing(i);
  }
  const auto box = carry::MaskBox::at<Depth, Read>(args, blocks - 1,
                                                   [](unsigned n) { return std::countr_zero(n); });
  for (unsigned list = 0; list < volume / tile; ++list) {
    for (unsigned start = 0; start < tile; start += span) {
      carry::DigitProjection<Depth, rows> projection{};
      projection.bind(box, span, Read ? 0 : start, list, 0);
      if (projection.leading != side.order[0]) return false;
      unsigned bytes = 0;
      for (int i = 0; i < Depth; ++i) {
        const auto src = projection.source[i];
        if (src.raw % 128 || (16u << src.map) != src.panel.bytes) return false;
        if constexpr (!Read) {
          const auto stride = carry::FoldTransfer<Depth>::group_stride(src.panel.bytes);
          for (unsigned group = 0; group < 4; ++group) {
            const auto first = group * stride;
            const auto expected = 4 * group * std::max(32u, src.panel.bytes);
            if (first != expected || first % 128 || 4 * src.panel.bytes > stride) return false;
          }
        }
        bytes += src.panel.bytes;
      }
      if (bytes != projection.bytes) return false;
      if constexpr (!Read) {
        for (unsigned count = 0; count <= rows; ++count) {
          const auto groups = carry::FoldTransfer<Depth>::groups_for(count);
          if (groups * (4 * projection.bytes) != ((count + 3) & ~3u) * bytes) return false;
        }
      }
      for (unsigned k = 0; k < span; ++k) {
        unsigned index = list * tile + start + k;
        for (int j = 0; j < Depth; ++j) {
          const unsigned i = side.order[j], extent = extents[i];
          const unsigned digit = args.widths[i] - extent + index % extent;
          index /= extent;
          const auto src = projection.source[i];
          const unsigned delta = projection.advance(i, Read ? start : 0);
          const unsigned x = src.panel.x + (delta & ~15u);
          const unsigned displacement = src.panel.displacement + (delta & 15);
          const unsigned local = displacement + ((k >> src.shift) & src.mask);
          if (x % src.panel.bytes || local >= src.panel.bytes || x + local != digit) return false;
          if constexpr (Read) {
            if (!j && src.mask >= 64) return false;
            if (j) {
              if (src.mask >= 8) return false;
              typename carry::ReadBand<Depth>::Outside outside{
                  {0x03020100u, 0x07060504u},
                  src.shift | (src.mask << 4) | ((displacement & 7) << 8)};
              if (outside.value(k) + (displacement & 8) != local) return false;
            }
          }
        }
      }
    }
  }
  return true;
}

template <int Depth>
bool valid(const CarryPlan& plan, unsigned volume, unsigned fold, unsigned read) {
  const auto r = fsla::plan::carry_route<Depth>(plan);
  const auto n = std::min(128u, fold);
  if (r.volume != volume || r.fold != fold || r.read != read || r.fragment != n
      || r.active != std::min(4u, (volume + 4 * n - 1) / (4 * n))
      || r.end > CarryBlock::kRequiredBytes || !std::has_single_bit(r.split) || r.split > n / 2
      || r.band > read || r.band < 16 || r.groups < 1 || r.groups > 2)
    return false;
  const auto pitch = [](const auto& side, unsigned span) {
    unsigned bytes = 0;
    for (unsigned i = 0; i < Depth; ++i) {
      unsigned extent = side.extent[side.order[i]];
      bytes += std::max(32u, std::min(extent, span));
      span = std::max(1u, span / extent);
    }
    return bytes;
  };
  unsigned end = CarryBlock::kFixedBytes;
  const auto fp = 64 * pitch(plan.fold, n);
  const auto rp = std::max(4096u, 128u * pitch(plan.read, r.band));
  const unsigned extra = std::max(128 * n + fp, rp) - rp;
  const auto both = end + 4 * rp + 2 * r.active * extra;
  const unsigned groups = 2 * r.active <= 4 && both <= CarryBlock::kRequiredBytes ? 2 : 1;
  const unsigned staffed = groups * r.active;
  if (r.groups != groups || r.staffed() != staffed) return false;
  if (fp != r.fold_pitch || rp != r.read_pitch || r.panel_bytes != 128 * n) return false;
  for (unsigned i = 0; i < 4; ++i) {
    const bool save = i == 3 && i < r.active;
    if (i < staffed && r.owner(i) != i % r.active) return false;
    if (r.base(i) != end || r.saves_mass(i) != save) return false;
    for (unsigned q = 0; q < 4; ++q) {
      const auto read_at = r.landing(i, q, true);
      if (read_at != end + q * (rp / 4) || read_at % 128 || rp / 4 < 1024) return false;
      if (i < staffed) {
        const auto fold_at = r.landing(i, q, false);
        if (fold_at != end + 128 * n + q * (fp / 4) || fold_at % 128) return false;
      }
    }
    end += std::max(i < staffed ? 128 * n + fp : 0u, rp + (save ? 4096u : 0u));
  }
  return end == r.end && projections<Depth, false>(plan, volume, fold, n)
         && projections<Depth, true>(plan, volume, read, r.band);
}

template <int Depth>
bool shapes(CarryPlan& plan, int axis = 0, unsigned volume = 1) {
  if (axis == Depth) {
    //: Traverse the same box in opposite orders. Both leading levels must span a line.
    if (plan.box[0] < 16 || plan.box[Depth - 1] < 16) return true;
    for (int i = 0; i < Depth; ++i) {
      plan.read_box[i] = plan.box[i];
      plan.fold.order[i] = i;
      plan.read.order[i] = Depth - 1 - i;
    }
    const auto map = fsla::carry::blackwell::StateMap::of<Depth>(
        plan, [](unsigned n) { return std::countr_zero(n); });
    plan.group = 1;
    for (unsigned x = 0; x < volume; ++x) {
      unsigned y = 0, left = x;
      for (int i = 0; i < Depth; ++i) {
        y = y * plan.box[i] + left % plan.box[i];
        left /= plan.box[i];
      }
      if (map.template permute<Depth>(x, map.read_shift) != y) return false;
      const auto target = map.template target<Depth>(x, 0);
      if (target.peer || target.leaf != y) return false;
    }
    for (unsigned f = 16; f <= volume; f *= 2) {
      for (unsigned r = 16; r <= volume; r *= 2) {
        unsigned left = f, right = r;
        for (int i = 0; i < Depth; ++i) {
          const int j = Depth - 1 - i;
          plan.fold.order[i] = i;
          plan.read.order[i] = j;
          left /= plan.fold.extent[i] = std::min<unsigned>(left, plan.box[i]);
          right /= plan.read.extent[j] = std::min<unsigned>(right, plan.box[j]);
        }
        if (!valid<Depth>(plan, volume, f, r)) {
          std::fprintf(stderr, "depth=%d volume=%u fold=%u read=%u\n", Depth, volume, f, r);
          return false;
        }
      }
    }
    return true;
  }
  for (unsigned w = 1; w <= 256 && w * volume <= CarryBlock::kVolume; w *= 2) {
    plan.box[axis] = w;
    if (!shapes<Depth>(plan, axis + 1, volume * w)) return false;
  }
  return true;
}

bool widths() {
  CarryPlan plan{};
  return shapes<1>(plan) && shapes<2>(plan) && shapes<3>(plan) && shapes<4>(plan);
}

namespace bw = fsla::carry::blackwell;

template <unsigned Count>
bool slot_keys() {
  bw::Visit<Count> visit;
  for (unsigned j = 0; j < 5 * Count; ++j) {
    if (visit.stage() != j % Count || visit.parity() != j / Count % 2) return false;
    visit.advance();
  }
  bw::Shards<unsigned, Count> slots{};
  for (unsigned i = 0; i < Count; ++i) slots[i] = i;
  for (unsigned key = 0; key < CarryBlock::kWorkers; ++key)
    if (slots[key] != key % Count) return false;
  return true;
}

bool origins() {
  CarryPlan plan{};
  plan.group = 1;
  plan.read_box[0] = plan.box[0] = 64;
  plan.read_box[1] = plan.box[1] = 16;
  plan.fold.order[1] = plan.read.order[0] = 1;
  plan.fold.extent[0] = plan.read.extent[1] = 16;
  plan.fold.extent[1] = plan.read.extent[0] = 2;
  bw::ScheduleInputs args{};
  args.record = &plan;
  args.widths[0] = 256;
  args.widths[1] = 128;
  const auto log = [](unsigned n) { return unsigned(std::countr_zero(n)); };
  for (unsigned block = 0; block < 192; ++block) {
    const auto w = bw::MaskBox::at<2, false>(args, block, log);
    const auto r = bw::MaskBox::at<2, true>(args, block, log);
    const unsigned x = block % 4 * 64, y = block / 4 % 8 * 16;
    if (w.writer != block / 32 || r.writer != w.writer || w.tile_bits != 5 || r.tile_bits != 5)
      return false;
    for (unsigned i = 0; i < 32; ++i)
      if (w.column(0, i) != x / 16 + i % 4 || w.column(1, i) != y / 2 + i / 4
          || r.column(0, i + 96) != x / 2 + i % 32 || r.column(1, i + 96) != y / 16)
        return false;
  }
  return true;
}

bool boundaries() {
  for (unsigned tiles = 1; tiles <= 64; tiles *= 2)
    for (unsigned terms = 1; terms <= 16; ++terms)
      for (unsigned n : {0, 1, 127, 128, 129, 257, 4095, 4096}) {
        const auto count = bw::ReadStripe::count(n);
        std::vector<unsigned> seen(tiles * terms * count);
        for (unsigned s = 0; s < 4; ++s) {
          const auto a = bw::ReadAssignment::of(tiles, terms, s);
          if (!a.width || !a.parts || !a.step || a.first % a.width) return false;
          for (unsigned i = a.first; i < tiles * terms; i += a.step) {
            if (i / tiles != (i + a.width - 1) / tiles) return false;
            for (unsigned b = 0; b < a.width; ++b)
              for (unsigned k = a.start(count); k < a.end(count); ++k) {
                if (k >= count || ++seen[(i + b) * count + k] != 1) return false;
                const auto stripe = bw::ReadStripe::at(n, k);
                auto v = stripe.encode(3, i + b, std::countr_zero(tiles), k % 4);
                if (v.w * tiles + v.z != i + b || stripe.rows != std::min(n - 128 * k, 128u)
                    || (v.y & 511) != (n == 4096 ? 32 + k * 8 : (k % 4) * 8))
                  return false;
              }
          }
        }
        if (std::count(seen.begin(), seen.end(), 1u) != seen.size()) return false;
      }
  for (unsigned tokens = 1; tokens <= 8193; ++tokens) {
    bw::ScheduleInputs args{};
    args.tokens = tokens;
    unsigned total = 0;
    for (unsigned w = 0; w <= args.words(); ++w) {
      const auto mask = args.valid_bits(w);
      total += std::popcount(mask);
      if (mask && (w >= args.words() || (mask & (mask + 1)))) return false;
    }
    if (total != tokens) return false;
  }
  for (unsigned width = 1; width <= 128; width *= 2) {
    for (unsigned x = 0; x < 256; x += width) {
      const auto panel = bw::DigitPanel::at(x, width);
      if (panel.x + panel.displacement != x || panel.bytes != std::max(16u, width)
          || panel.x % panel.bytes || panel.column() >= bw::DigitMaps::kWidths
          || (16u << panel.column()) != panel.bytes)
        return false;
    }
  }
  if (bw::DigitMaps::height(false) != 16 || bw::DigitMaps::height(true) != 32) return false;
  return bw::PacketRows::coordinate(4096, 4095, true) == 8191
         && bw::PacketRows::coordinate(4096, 65535, false) == bw::PacketRows::kInactive;
}

bool panel_coverage() {
  for (unsigned n = 16; n <= 128; n *= 2) {
    for (unsigned width = 16; width <= n; width *= 2)
      for (unsigned split : {width / 2, n / 2}) {
        const auto length = bw::FoldTiles::octets(width, split);
        std::vector<unsigned> seen(8 * n);
        for (unsigned q = 0; q < 4; ++q) {
          for (unsigned j = 0; j < n / 16; ++j) {
            for (unsigned first = 0; first < 32; first += 8) {
              unsigned banks = 0;
              for (unsigned lane = first; lane < first + 8; ++lane) {
                const unsigned k = lane % 16;
                const auto delta =
                    (j / length) * width + bw::FoldTiles::offset(j % length, k, length);
                const auto leaf = delta + (lane / 16) * split;
                if (leaf >= n || leaf % 8 || bool(leaf & split) != bool(lane / 16)) return false;
                const unsigned line = bw::FoldTiles::line(leaf, k, q);
                if (16 * line != 16 * bw::FoldTiles::line((lane / 16) * split, k, q) + 64 * delta)
                  return false;
                if (line / 32 != leaf / 8 || ((line % 32) / 4) * 2 + (line & 1) != k
                    || (((line >> 1) ^ (k >> 2)) & 1) != (q & 1))
                  return false;
                if (++seen[(q / 2) * 4 * n + line] != 1) return false;
                banks |= 1u << (line % 8);
              }
              if (banks != 255) return false;
            }
          }
        }
        for (auto count : seen)
          if (count != 1) return false;
      }
  }
  return true;
}

bool fold_turns() {
  for (unsigned groups : {1, 2}) {
    for (unsigned span = 1; span <= 256; ++span) {
      const unsigned first = 256 - span;
      std::array<unsigned, 256> seen{};
      for (unsigned g = 0; g < groups; ++g) {
        const bw::FoldTurns turns{groups, g};
        for (unsigned j = 0; j < turns.count(span); ++j) {
          const unsigned i = turns.ordinal(j);
          if (i >= span || i % groups != g || ++seen[i] != 1) return false;
          for (unsigned lane = 0; lane < 32; ++lane) {
            const auto start = bw::FoldPacket::consecutive(first + g, lane);
            const auto step = bw::FoldPacket::advance(0, groups);
            const auto pair = start + j * step;
            if (pair != bw::FoldPacket::consecutive(first + i, lane)) return false;
          }
        }
      }
      if (std::count(seen.begin(), seen.end(), 1u) != span) return false;
    }
  }
  return true;
}

bool fold_snapshots() {
  for (unsigned fan = 0; fan <= 6; ++fan)
    for (unsigned groups : {1, 2})
      for (unsigned rank = 0; rank < 4; ++rank) {
        std::array<bool, 32> seen{};
        const unsigned lists = 4 >> std::min(fan, 2u);
        for (unsigned g = 0; g < groups; ++g) {
          const bw::FoldTurns turns{groups, g};
          const auto shift = turns.shift(fan);
          for (unsigned j = 0; j < (8u >> shift); ++j) {
            for (unsigned lane = 0; lane < 32; ++lane) {
              const auto turn = 4 * j + lane / 8;
              const auto start = bw::FoldRun::packet(fan, rank, turns.ordinal(lane / 8));
              const auto packet = start + ((4 * j) << shift);
              const auto expected = turns.ordinal(turn) * lists + (rank >> fan);
              if (packet != expected || packet >= 32) return false;
              if (!(lane % 8)) {
                if (seen[packet]) return false;
                seen[packet] = true;
              }
              if (bw::TokenPayload::word(packet, lane % 8) >= 256) return false;
            }
          }
        }
        if (std::count(seen.begin(), seen.end(), true) != 32 / lists) return false;
      }
  return true;
}

bool fold_runs() {
  for (unsigned volume = 16; volume <= 1024; volume *= 2)
    for (unsigned f = 16; f <= volume; f *= 2) {
      const unsigned n = std::min(f, 128u);
      const bw::FoldGeometry g{volume / n, unsigned(std::countr_zero(f / n))};
      unsigned fragments = 0;
      for (unsigned d = 0; d < g.destinations(); ++d) {
        for (unsigned length : {1, 15, 16, 17, 127, 128, 129, 4095, 4096}) {
          const auto rounds = (length + 15) / 16;
          for (unsigned at = 0; at < rounds;) {
            unsigned span = length == 4096 ? rounds : std::min(32 / g.lists(), rounds - at);
            const bw::FoldRun run{d, at, span, g.fan_bits, length | (length << 16), 4096u << 16};
            const auto copy = bw::FoldRun::decode(run.encode(11), g.fan_bits);
            if (copy.destination != d || copy.first != at || copy.rounds != span
                || copy.fan_bits != g.fan_bits || copy.length(0) != length
                || copy.length(1) != length || copy.length(2) || copy.length(3) != 4096)
              return false;
            for (unsigned b = 0; b < 4 && d * 4 + b < g.fragments; ++b) {
              if (g.list(d, b) != (4 * d + b) * n / f) return false;
              for (unsigned k = 0; length != 4096 && k < span; ++k)
                if (bw::FoldRun::packet(copy.fan_bits, b, k) >= 32
                    || bw::FoldRun::packet(copy.fan_bits, b, k) != k * g.lists() + b * n / f)
                  return false;
            }
            at += span;
          }
        }
        fragments += std::min(4u, g.fragments - 4 * d);
      }
      if (fragments * n != volume) return false;
    }
  return true;
}

bool tensor_slots() {
  using Tiles = bw::FoldTiles;
  for (unsigned phases = 0; phases < 16; ++phases) {
    std::array<bool, Tiles::kColumns> live{};
    const auto reserve = [&](unsigned start, unsigned count) {
      if (start % 8 || start + count > live.size()) return false;
      for (unsigned k = start; k < start + count; ++k) {
        if (live[k]) return false;
        live[k] = true;
      }
      return true;
    };
    if (!reserve(0, 256) || !reserve(Tiles::kState, 8)) return false;
    for (unsigned t = 0; t < 4; ++t) {
      const bool read = (phases >> t) & 1;
      for (unsigned s = 0; s < CarryBlock::kReadBatch; ++s)
        if (!reserve(Tiles::input_column(t, s), 8)) return false;
      if (read && !reserve(Tiles::partial_column(t), 40)) return false;
      if ((!read || t != 3) && !reserve(Tiles::mass_column(t), 8)) return false;
    }
  }
  return true;
}

bool mass_layout() {
  for (unsigned n = 16; n <= 128; n *= 2) {
    std::array<unsigned, 1024> seen{};
    std::array<bool, 4 * 128 * 8> occupied{};
    for (unsigned t = 0; t < 4; ++t)
      for (unsigned q = 0; q < 4; ++q)
        for (unsigned lane = 0; lane < 32; ++lane)
          for (unsigned c = 0; c < 8; ++c) {
            const auto slot = bw::MassCell::at(n, t, q, lane, c);
            if (!slot.owner || slot.leaf >= seen.size()) continue;
            const unsigned x = slot.leaf;
            const unsigned bank = x / n % 4, d = x / (4 * n);
            unsigned row = x % n;
            if (n <= 32) row = (row / 8) * 16 + row % 8;
            if (n != 128) row += (bank / 2) * (n > 32 ? n : 2 * n);
            if (n == 16) row = (row / 16) * 32 + row % 16;
            const unsigned col = 2 * (d / 4 + (n == 128 ? bank / 2 : 0)) + bank % 2;
            if (t != d % 4 || 32 * q + lane != row || c != col || ++seen[x] != 1) return false;
            for (unsigned half = 0; half < 2; ++half) {
              const auto step = n <= 32 ? 0 : (n == 128 ? bank & 2 : 0) + half;
              const auto page = d / 4 + bw::MassCell::selector(step);
              const auto r = row + (n <= 32 ? 8 * half : 0);
              const auto k = 2 * page + bank % 2;
              if (r >= 128 || k >= 8 || k != c + (n >= 64 ? 4 * half : 0)) return false;
              const auto index = (t * 128 + r) * 8 + k;
              if (occupied[index]) return false;
              occupied[index] = true;
            }
          }
    if (std::count(seen.begin(), seen.end(), 1u) != 1024) return false;
  }
  std::array<unsigned, 32> channels{};
  for (unsigned p = 0; p < 32; ++p) {
    auto ch = bw::StateMap::channel(p);
    if (ch >= 32 || ++channels[ch] != 1) return false;
    for (unsigned side = 0; side < 2; ++side) {
      const auto k = (p % 8) + 8 * side;
      const auto pos = bw::FoldPacket::position(k), src = bw::FoldPacket::owner(k);
      if (pos != 2 * (p % 8) + side || src / 4 != p % 8 || src % 4 != side) return false;
    }
  }
  return true;
}

//: Independently decode the MN-major core matrices in the 64-byte swizzle descriptor.
bool read_image() {
  for (unsigned bits = 4; bits <= 8; ++bits) {
    const unsigned span = 1u << bits;
    std::array<bool, 1024 * 40> seen{};
    for (unsigned y = 0; y < 1024; ++y) {
      const auto slab = y & ~15u;
      const auto leading = bw::ReadImage::leading(y / span, span);
      const auto desc = fsla::ops::MatrixDescriptor::mn<64>(4 * slab, leading, 32).value;
      for (unsigned c = 0; c < 40; ++c) {
        unsigned line = (desc & 32767) + (c / 32) * ((desc >> 16) & 32767)
                        + ((y % 16) / 8) * ((desc >> 32) & 16383) + 4 * (y % 8) + (c % 32) / 8;
        line ^= (line >> 3) & 3;
        const unsigned address = 8 * line + c % 8;
        const auto expected =
            c < 32 ? (bw::ReadImage::value(y) ^ (c / 8)) : bw::ReadImage::mass(y, bits);
        if ((desc >> 61) != 4 || line != expected || address >= seen.size() || seen[address])
          return false;
        seen[address] = true;
      }
    }
  }
  return true;
}

template <int D>
bool exchange(CarryPlan plan, unsigned group) {
  const auto log = [](unsigned n) { return unsigned(std::countr_zero(n)); };
  plan.group = group;
  const auto map = bw::StateMap::of<D>(plan, log);
  bw::ScheduleInputs args{};
  args.record = &plan;
  unsigned outside = 1;
  for (int j = 0; j < D; ++j) {
    const auto span = plan.enclosing(j);
    args.widths[j] = topology_width<D>(plan, j);
    outside *= args.widths[j] / span;
  }
  for (unsigned block : {0u, outside - 1, outside, 2 * outside - 1}) {
    std::vector<unsigned> seen(group * 1024);
    for (unsigned s = 0; s < group; ++s) {
      const auto f = bw::MaskBox::at<D, false>(args, block * group + s, log);
      if (f.writer != block / outside) return false;
      for (unsigned x = 0; x < 1024; ++x) {
        const auto dst = map.template target<D>(x, s);
        if (dst.peer >= group || dst.leaf >= 1024 || ++seen[dst.peer * 1024 + dst.leaf] != 1)
          return false;
        const auto r = bw::MaskBox::at<D, true>(args, block * group + dst.peer, log);
        if (r.writer != f.writer) return false;
        unsigned fx = x, rx = dst.leaf, fa = f.origin, ra = r.origin;
        for (int j = 0; j < D; ++j) {
          const auto u = plan.fold.order[j], v = plan.read.order[j];
          fa += (fx % plan.box[u]) << (8 * u);
          fx /= plan.box[u];
          ra += (rx % plan.read_box[v]) << (8 * v);
          rx /= plan.read_box[v];
        }
        if (fa != ra) return false;
      }
    }
  }
  return true;
}

//: Opposed density orders, including a prefix split across two levels on either side.
template <int D>
bool partitions(unsigned group, unsigned f, unsigned r, std::array<unsigned, D> axes) {
  CarryPlan p{};
  p.group = group;
  for (int i = 0; i < D; ++i) {
    p.fold.order[i] = axes[i];
    p.read.order[i] = axes[D - 1 - i];
    p.box[i] = p.read_box[i] = p.fold.extent[i] = p.read.extent[i] = 1;
  }
  const auto set = [&](auto* dims, unsigned first, unsigned last) {
    dims[axes[0]] = D >= 3 ? std::min(first, 16u) : first;
    if constexpr (D >= 3) dims[axes[1]] = first / dims[axes[0]];
    dims[axes[D - 1]] = D == 4 ? std::min(last, 16u) : last;
    if constexpr (D == 4) dims[axes[D - 2]] = last / dims[axes[D - 1]];
  };
  set(p.box, f, r / group);
  set(p.read_box, f / group, r);
  set(p.fold.extent, f, 1);
  set(p.read.extent, 1, r);
  return valid<D>(p, 1024, f, r) && exchange<D>(p, group);
}

bool distributed_boxes() {
  for (unsigned group : {2u, 4u})
    for (unsigned f = 16; f <= 128; f *= 2) {
      const unsigned r = group * 1024 / f;
      if (r > 256) continue;
      if (!partitions<2>(group, f, r, {0, 1}) || !partitions<3>(group, f, r, {2, 0, 1})
          || !partitions<4>(group, f, r, {3, 1, 0, 2}))
        return false;
    }
  return true;
}

//: Cluster shared addresses include a rank byte. Neither the local start line nor
//: the leading offset can depend on that byte, even for a logical group of one.
bool local_descriptors() {
  using fsla::ops::MatrixDescriptor;
  for (unsigned rank = 0; rank < CarryBlock::kMaxCluster; ++rank) {
    for (unsigned byte = 0; byte < 256 * 1024; byte += 16) {
      const auto address = (rank << 24) | byte;
      const unsigned line = MatrixDescriptor::local_line(address);
      if (line != byte / 16) return false;
      const auto panel = MatrixDescriptor::mn<0>(line, 8, 32);
      const auto selector = MatrixDescriptor::mn<0>(line, 8, 16);
      const auto read = MatrixDescriptor::mn<64>(line, bw::ReadImage::leading(0, 64), 32);
      if (((panel.value >> 16) & 32767) != 8 || ((selector.value >> 16) & 32767) != 8
          || ((read.value >> 16) & 32767) != 4096)
        return false;
    }
  }
  return true;
}

bool mass_lanes() {
  for (unsigned n = 16; n <= 128; n *= 2) {
    std::array<unsigned, 1024> seen{};
    for (unsigned team = 0; team < (n == 128 ? 2 : 4); ++team)
      for (unsigned rank = 0; rank < 4; ++rank)
        for (unsigned lane = 0; lane < 32; ++lane) {
          const auto m = bw::MassLane::at(n, lane);
          for (unsigned col = 0; col < (n == 128 ? 4 : 2); ++col) {
            const auto data = [&](unsigned i) { return float(8 * m.owner + i) - 19.25f; };
            const auto v = m.select(data(col), data(col + 2), data(col + 4), data(col + 6));
            if (v != data(col + 2 * m.slot)) return false;
            const auto slot = bw::MassCell::at(n, team, rank, m.owner, col + 2 * m.slot);
            if (!slot.owner || slot.leaf >= 1024 || ++seen[slot.leaf] != 1) return false;
          }
        }
  }
  return true;
}

bool fold_lanes() {
  for (unsigned lane = 0; lane < 32; ++lane) {
    const unsigned token = 2 * (lane / 4);
    for (unsigned start = 0; start < 256; ++start) {
      const auto initial = bw::FoldPacket::consecutive(start, lane);
      for (unsigned i = 0; i < 256 - start; ++i) {
        const auto pair = bw::FoldPacket::advance(initial, i);
        const unsigned base = (start + i) * 16 + token;
        if ((pair & 65535) != base || (pair >> 16) != base + 1) return false;
      }
    }
    for (unsigned width = 8; width <= 128; width += 8)
      for (unsigned slice = 0; slice * 32 < width; ++slice) {
        const auto slot = bw::FoldLane::at(lane, slice, width);
        const auto column = slice * 32 + 8 * (lane % 4);
        if (slot.column != (column < width ? column : 0)) return false;
        for (unsigned count = 0; count <= 16; ++count) {
          for (unsigned h = 0; h < 2; ++h)
            if ((slot.value + h < count) != (column < width && token + h < count)) return false;
          const auto index = token + lane % 4;
          if ((slot.scale < count) != (lane % 4 < 2 && index < count)) return false;
          if (slot.scale < count && slot.scale != index) return false;
        }
      }
  }
  return true;
}

//: Exhaust all outside digit strings, then all 256 leading bytes per distinct
//: rounded factor. Each byte is exactly representable in either coordinate system.
bool read_coefficients() {
  const auto bf = [](float v) {
    unsigned bits = std::bit_cast<unsigned>(v);
    return (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
  };
  const auto unpack = [](unsigned h) { return std::bit_cast<float>(h << 16); };
  for (int depth = 1; depth <= 4; ++depth) {
    const auto unit = static_cast<float>(std::pow(255.0, -depth));
    const auto scaled = bw::ScheduleInputs::read_unit(depth);
    std::array<bool, 1 << 16> seen{};
    for (unsigned digits = 0; digits < (1u << (8 * (depth - 1))); ++digits) {
      float plain = unit, shifted = scaled;
      for (int k = 0; k < depth - 1; ++k) {
        const auto digit = static_cast<float>((digits >> (8 * k)) & 255);
        plain *= digit;
        shifted *= digit;
      }
      const auto a = bf(plain), b = bf(shifted);
      if (b != (a ? a + 133 * 128 : 0) || b >= 0x7f80) return false;
      if (seen[a]) continue;
      seen[a] = true;
      for (unsigned lead = 0; lead < 256; ++lead) {
        if (bf(unpack(a) * static_cast<float>(lead)) != bf(unpack(b) * unpack(lead))) return false;
      }
    }
  }
  return true;
}

bool tensor_maps() {
  using Maps = bw::DigitMaps;
  std::array<bool, 2 * Maps::kWidths * fsla::plan::kCarryMaxLevels> used{};
  for (unsigned level = 0; level < fsla::plan::kCarryMaxLevels; ++level)
    for (unsigned col = 0; col < Maps::kWidths; ++col)
      for (bool rect : {false, true}) {
        const auto slot = Maps::slot(level, col, rect);
        if (slot >= used.size() || used[slot]) return false;
        used[slot] = true;
      }
  for (unsigned lane = 0; lane < 32; ++lane)
    if ((lane & 3) < 2 && ((lane + 1) >> 1) != 2 * (lane >> 2) + lane % 4) return false;
  return true;
}

bool read_rows() {
  for (unsigned n = 1; n <= 128; ++n)
    for (unsigned team = 0; team < 4; ++team) {
      std::array<unsigned, 128> seen{};
      for (unsigned rank = 0; rank < 4; ++rank)
        for (unsigned lane = 0; lane < 32; ++lane) {
          const unsigned q = rank ^ team;
          const unsigned i = 32 * q + lane;
          const unsigned lo = 3 * (i & ~1u);
          const auto rows = bw::ReadRows::of(8, n, q, lane, lo | ((lo + 3) << 16));
          if ((lane < rows.count) != (i < n) || rows.id != 3 * i || rows.implicit) return false;
          const auto dense = bw::ReadRows::of(32 + 248, 128, q, lane, 0);
          if (!dense.implicit || dense.count != 32 || dense.id != 3968 + i) return false;
          for (unsigned turn = 0; turn < 2; ++turn) {
            const unsigned src = 16 * turn + lane / 2;
            const auto vec = bw::ReadDrain::vector(src, lane % 2);
            if (vec != 32 * turn + (lane ^ ((lane >> 3) & 1))) return false;
            if (src < rows.count && !(lane & 1)) ++seen[32 * q + src];
          }
        }
      for (unsigned i = 0; i < 128; ++i)
        if (seen[i] != (i < n)) return false;
    }
  return true;
}

bool schedule() {
  std::array<unsigned, 256> words{};
  for (unsigned p = 0; p < 32; ++p)
    for (unsigned j = 0; j < 8; ++j) {
      const auto word = bw::TokenPayload::word(p, j);
      if (word >= 256 || ++words[word] != 1) return false;
    }
  for (unsigned width : {1, 2, 4}) {
    const auto size = bw::IdStage::capacity(width);
    std::vector<unsigned> storage(sizeof(bw::IdStage) / 2);
    for (unsigned b = 0; b < width; ++b) {
      const auto pos = bw::IdStage::base(b, width);
      if (pos % 8 || pos + size > storage.size()) return false;
      for (unsigned j = pos; j < pos + size; ++j)
        if (++storage[j] != 1) return false;
    }
  }
  //: The interval endpoints can bisect the same word. Include runs starting at bit 31.
  std::mt19937 random(189);
  for (unsigned i = 0; i < 96; ++i) {
    bw::WordRun src{};
    std::vector<unsigned> tokens;
    for (unsigned j = 0; j < 4; ++j) {
      src.begin[j] = tokens.size();
      src.bits[j] = i == 0 ? ~0u : i == 1 ? 0u : i == 2 ? 0x80000000u : random();
      for (unsigned k = 0; k < 32; ++k)
        if (src.bits[j] >> k & 1) tokens.push_back(j * 32 + k);
    }
    for (unsigned first = 0; first <= tokens.size(); ++first)
      for (unsigned end = first; end <= tokens.size(); ++end) {
        auto cut = src.slice(first, end);
        unsigned ordinal = first;
        for (unsigned j = 0; j < 4; ++j) {
          if (cut.bits[j] && cut.begin[j] + first != ordinal) return false;
          for (unsigned x = cut.bits[j]; x; x &= x - 1) {
            const auto pos = std::popcount((x - 1) & ~x);
            if (ordinal >= end || tokens[ordinal++] != 32 * j + pos) return false;
          }
        }
        if (ordinal != end) return false;
      }
  }
  return true;
}
}  // namespace

int main() {
  if (!local_descriptors()) return 15;
  if (!read_image()) return 12;
  if (!distributed_boxes()) return 13;
  if (!mass_lanes()) return 14;
  if (!read_coefficients()) return 9;
  if (!tensor_maps()) return 10;
  if (!fold_lanes()) return 11;
  if (!read_rows()) return 7;
  if (!mass_layout() || !tensor_slots()) return 6;
  if (!widths()) return 1;
  if (!schedule()) return 2;
  if (!origins()) return 3;
  if (!boundaries()) return 4;
  if (!panel_coverage() || !fold_runs() || !fold_turns() || !fold_snapshots()) return 5;
  if (!slot_keys<1>() || !slot_keys<2>() || !slot_keys<4>() || !slot_keys<16>()) return 8;
  return 0;
}
