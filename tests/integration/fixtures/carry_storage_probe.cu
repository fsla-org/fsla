// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Host checks of team storage, mask routing and published read programs.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <string_view>
#include <vector>

#include "common/carry/cluster_policy.cuh"
#include "common/carry/fold.cuh"
#include "common/carry/adjoint.cuh"
#include "common/carry/image.cuh"
#include "common/carry/read_worker.cuh"
#include "common/carry/expansion.cuh"
#include "common/carry/mask_supply.cuh"
#include "common/carry/schedule.cuh"
#include "plan/carry_plan.h"

namespace {
using fsla::plan::CarryBlock;
using fsla::plan::CarryPlan;

//: Exercise whole-wave rounding, residency fallback and writer boundaries without a GPU.
constexpr bool cluster_admission() {
  using fsla::carry::physical_cluster;
  constexpr auto residency = [](unsigned width) { return width == 16 ? 7 : width == 8 ? 15 : 36; };
  if (physical_cluster(128, 128, 148, 16, residency) != 4
      || physical_cluster(512, 128, 148, 16, residency) != 16
      || physical_cluster(512, 128, 148, 8, residency) != 8
      || physical_cluster(512, 4, 148, 16, residency) != 4
      || physical_cluster(512, 128, 148, 1, residency) != 1)
    return false;
  constexpr auto eight = [](unsigned width) { return width == 8 ? 1 : 0; };
  for (int local = 1; local <= 12; ++local) {
    for (int blocks = (local - 1) * 12 + 1; blocks <= local * 12; ++blocks) {
      if (blocks % 8) continue;
      const auto expected = 4 * (blocks / 8) <= 5 * local ? 8u : 1u;
      if (physical_cluster(blocks, 8, 12, 16, eight) != expected) return false;
    }
  }
  return true;
}

static_assert(cluster_admission());

//: All three role groups consume each page. Only value and expansion
//: groups own state. Both scans share the same launch envelope.
constexpr bool forward_teams() {
  using F = CarryBlock::Teams;
  if (F::kWarps * 32 != 896 || F::kWarps * 32 * F::kRegisters != 64512) return false;
  std::array<unsigned, CarryBlock::kReadTeams> members{};
  unsigned owners = 0;
  for (unsigned warp = CarryBlock::kSchedulers; warp < F::kWarps; ++warp) {
    const auto group = (warp - CarryBlock::kSchedulers) / CarryBlock::kStreamWarps;
    ++members[group % CarryBlock::kReadTeams];
    owners += warp < F::kDigits;
  }
  for (auto n : members)
    if (n != F::kTeamWarps || n != 12) return false;
  return owners == CarryBlock::kWorkers && F::kParticipants == 24;
}

static_assert(forward_teams());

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

//: Validate each fixed supplier against the actual request at every destination.
template <int Depth>
bool suppliers(const fsla::carry::MaskBox& box, unsigned volume, unsigned tile, unsigned share) {
  using namespace fsla::carry;
  const auto n = std::min(2 * share, tile);
  const FoldGeometry g{volume / n, unsigned(std::countr_zero(tile / n)), 128 / share};
  const auto origin = [&](unsigned d, unsigned q) {
    const auto fragment = d * g.banks + q % g.banks;
    if (fragment >= g.fragments) return 0u;
    const auto offset = fragment * n + (q / g.banks) * (n * g.banks / 4);
    return DigitProjection<Depth, 16>::origin(box, offset, fragment * n / tile);
  };
  const uint4 first{origin(0, 0), origin(0, 1), origin(0, 2), origin(0, 3)};
  for (bool consecutive : {false, true}) {
    const auto bits = FoldSupply::distinctions(g, first, consecutive);
    for (unsigned team : {0u, 1u}) {
      unsigned readers[4]{};
      for (unsigned rank = 0; rank < 4; ++rank) {
        const auto owner = FoldSupply::bind(bits, team, rank).owner;
        if (owner >= 4 || FoldSupply::bind(bits, team, owner).owner != owner) return false;
        ++readers[owner];
        for (unsigned d = 0; d < g.destinations(); ++d) {
          const auto a = d * g.banks + rank % g.banks;
          const auto b = d * g.banks + owner % g.banks;
          if (a >= g.fragments || b >= g.fragments) {
            if (rank != owner) return false;
            continue;
          }
          const auto line = [&](unsigned r) { return origin(d, r) & 0xf0f0f0f0u; };
          if (line(rank) != line(owner)) return false;
          if (!consecutive
              && (a * n / tile != b * n / tile || rank / g.banks != owner / g.banks
                  || line(rank % g.banks) != line(owner % g.banks)))
            return false;
        }
      }
      for (unsigned q = 0; q < 4; ++q) {
        const auto group = FoldSupply::bind(bits, team, q);
        if (readers[group.owner] != group.readers) return false;
      }
    }
  }
  return true;
}

static_assert(fsla::carry::FoldSupply::distinctions({4, 2, 2}, {0, 8, 4, 12}, true) == 0);
static_assert(fsla::carry::FoldSupply::distinctions({4, 2, 2}, {0, 8, 4, 12}, false) == 2);
static_assert(fsla::carry::FoldSupply::distinctions({4, 0, 2}, {0, 8, 4, 12}, false) == 3);

//: Walk actual register and tensor-map coordinates against a mixed-radix decoder.
template <int Depth, bool Read, unsigned Share = 32, unsigned PacketRows = 16>
bool projections(const CarryPlan& plan, unsigned volume, unsigned tile, unsigned span) {
  namespace carry = fsla::carry;
  const auto& side = Read ? plan.read : plan.fold;
  constexpr unsigned rows = Read ? 32 : PacketRows;
  carry::blackwell::ScheduleInputs args{};
  const auto* extents = Read ? plan.read_box : plan.fold_box;
  unsigned blocks = plan.group;
  for (int i = 0; i < Depth; ++i) {
    args.widths[i] = topology_width<Depth>(plan, i);
    blocks *= args.widths[i] / plan.enclosing(i);
  }
  const auto box = carry::MaskBox::at<Depth, Read>(args, plan, blocks - 1,
                                                   [](unsigned n) { return std::countr_zero(n); });
  if constexpr (!Read && PacketRows == 16)
    if (!suppliers<Depth>(box, volume, tile, Share)) return false;
  for (unsigned list = 0; list < volume / tile; ++list) {
    carry::DigitPrefix<Depth> prefix{};
    unsigned previous = 0;
    typename carry::ReadBand<Depth>::template Factors<float> last{};
    carry::ReadBand<Depth> band{};
    for (unsigned start = 0; start < tile; start += span) {
      carry::DigitProjection<Depth, rows> projection{};
      projection.bind(box, span, projection.origin(box, Read ? 0 : start, list), 0);
      carry::DigitLayout layout{};
      projection.prepare(layout, box, span);
      carry::DigitProjection<Depth, rows> bound{};
      const auto entry = Read ? carry::read_entry<Depth>(box, list, start, span)
                              : make_uint4(projection.origin(box, start, list), 0, 0, 0);
      if constexpr (Read) {
        const auto actual = projection.origin(box, start, list);
        const auto aligned = actual & 0xf0f0f0f0u;
        const auto period = carry::ReadLanding::period<Depth>(box, tile, std::countr_zero(span));
        if (!period || carry::ReadLanding::starts(entry.x) != ((start / span) % period == 0)
            || (actual & 0xf8f8f8f8u) != (entry.x & 0xf8f8f8f8u)
            || carry::ReadLanding::starts(entry.x) != (!start || aligned != previous))
          return false;
        previous = aligned;
        if (carry::ReadLanding::starts(entry.x)) {
          for (int i = 0; i < Depth - 1; ++i) {
            const auto digit = ((actual >> (8 * i)) & 112) + 1;
            const auto lo = digit * 0x01010101u + 0x03020100u;
            band.aligned[i] = {lo, lo + 0x04040404u, lo + 0x08080808u, lo + 0x0c0c0c0cu};
          }
        }
        band.select_band(entry);
        const unsigned h = std::min<unsigned>(span, side.extent[side.order[0]]);
        if (!start) prefix.bind(projection.source);
        const auto lead = band.lead_mask(projection);
        const auto batch = carry::FoldTiles::read_steps(span) * 16;
        for (unsigned offset = 0; offset < span; offset += batch) {
          const auto k = start + offset;
          if (!(k & lead))
            last = band.factors(4 * (offset / h), 0.3125f, k, h, batch, batch / h, prefix,
                                [](float f) { return f; });
          const float factors[4] = {last.a, last.b, last.c, last.d};
          for (unsigned j = 0; j < batch; j += 16) {
            const auto x = projection.origin(box, k + j, list);
            float expected = 0.3125f;
            for (int i = 0; i < Depth - 1; ++i) expected *= 1 + ((x >> (8 * i)) & 127);
            const auto got = factors[j / 16];
            if (got != expected) {
              std::fprintf(stderr, "product %d %u %u %u %u %u %x: %g vs %g\n", Depth, Share, tile,
                           span, list, k + j, entry.x, got, expected);
              return false;
            }
          }
        }
      }
      bound.use(layout, 0, Read ? 0 : entry.x);
      if (bound.bytes != projection.bytes) return false;
      const unsigned selectors[3] = {entry.y, entry.z, entry.w};
      unsigned bytes = 0;
      for (int i = 0; i < Depth; ++i) {
        const auto src = projection.source[i];
        const auto actual = bound.source[i];
        if (actual.panel.bytes != src.panel.bytes || actual.gather != src.gather
            || actual.mask != src.mask)
          return false;
        if constexpr (Read) {
          const unsigned rank = i;
          if (actual.raw != 32 * rows * rank
              || actual.raw + rows * std::max(32u, actual.panel.bytes)
                     > rows * (32 * (Depth - 1) + std::max(32u, bound.bytes - 16 * (Depth - 1))))
            return false;
        } else if (actual.panel.x != src.panel.x
                   || actual.panel.displacement != src.panel.displacement || actual.raw != src.raw
                   || actual.shift != src.shift)
          return false;
        const auto physical = side.order[Depth - 1 - i];
        if (box.axis(i) != physical || src.raw % 128
            || src.gather != carry::DigitMaps::slot(physical, src.panel.column(), false)
            || src.gather + carry::DigitMaps::kWidths
                   != carry::DigitMaps::slot(physical, src.panel.column(), true))
          return false;
        if constexpr (!Read) {
          const auto stride = carry::DigitTransfer<Depth>::group_stride(src.panel.bytes);
          for (unsigned group = 0; group < rows / 4; ++group) {
            const auto first = group * stride;
            const auto expected = 4 * group * std::max(32u, src.panel.bytes);
            if (first != expected || first % 128 || 4 * src.panel.bytes > stride) return false;
          }
        }
        bytes += src.panel.bytes;
      }
      if (bytes != projection.bytes) return false;
      if constexpr (!Read) {
        carry::DigitTransfer<Depth> transfer{};
        for (int i = 0; i < Depth; ++i) transfer.raw[i] = bound.source[i].raw;
        for (bool identity : {false, true})
          for (unsigned pos = 0; pos < rows; ++pos) {
            carry::Expansion<Depth, Share> ex{};
            ex.bind(layout, transfer, entry.x, pos, identity);
            for (int i = 0; i < Depth; ++i) {
              const auto& src = projection.source[i];
              const auto gap = identity || src.panel.bytes >= 32 ? 0 : 16 * (pos & ~3u);
              const auto addr = src.raw + src.panel.displacement + pos * src.panel.bytes + gap;
              if (i == Depth - 1) {
                if (ex.leading != addr) return false;
              } else if (ex.other[i].base != addr || ex.other[i].shift != src.shift
                         || ex.other[i].mask != src.mask)
                return false;
            }
          }
        for (unsigned count = 0; count <= rows; ++count) {
          const auto groups = carry::DigitTransfer<Depth>::groups_for(count);
          if (groups * (4 * projection.bytes) != ((count + 3) & ~3u) * bytes) return false;
        }
      }
      for (unsigned k = 0; k < span; ++k) {
        unsigned index = list * tile + start + k;
        for (int j = 0; j < Depth; ++j) {
          const unsigned i = side.order[j], extent = extents[i];
          const unsigned digit = args.widths[i] - extent + index % extent;
          index /= extent;
          const unsigned slot = Depth - 1 - j;
          const auto src = projection.source[slot];
          const unsigned delta = projection.advance(slot, Read ? start : 0);
          const unsigned x = src.panel.x + (delta & ~15u);
          const unsigned displacement = src.panel.displacement + (delta & 15);
          const unsigned local = displacement + ((k >> src.shift) & src.mask);
          if (x % src.panel.bytes || local >= src.panel.bytes || x + local != digit) return false;
          if constexpr (!Read) {
            if (j) {
              const unsigned h = std::min<unsigned>(span, side.extent[side.order[0]]);
              const unsigned tuple = k / h;
              const typename carry::Expansion<Depth, Share>::Outside axis{displacement, src.shift,
                                                                          src.mask};
              // Reconstruct the per-lane leaf cut independently of the GPU.
              const unsigned cut = std::max(8u, std::min(32u, span / 2));
              const unsigned first = k & ~(cut - 1);
              const unsigned t = (k - first) / h;
              const unsigned begin = displacement + ((first >> src.shift) & src.mask);
              const auto pair = axis.pair(begin, h);
              if (t >= 2 || (begin & ~3u) + ((pair >> (4 * t)) & 15) != local) return false;
              const auto packed = axis.selectors(std::countr_zero(h));
              if (tuple >= 8 || (displacement & ~7u) + ((packed >> (4 * tuple)) & 15) != local)
                return false;
            }
          }
          if constexpr (Read) {
            if (((entry.x >> (8 * slot)) & 255) / 16 != x / 16) return false;
            if (!j && src.mask >= 64) return false;
            if (j) {
              if (src.mask >= 8) return false;
              const unsigned leading = side.order[0];
              const unsigned tuple = k / std::min<unsigned>(span, side.extent[leading]);
              typename carry::ReadBand<Depth>::Outside outside{{0x03020100u, 0x07060504u},
                                                               selectors[slot]};
              if ((outside.select(4 * tuple) & 255) + (displacement & 8) != local) return false;
            }
          }
        }
      }
    }
  }
  return true;
}

template <int Depth, unsigned Share = 32>
bool valid(const CarryPlan& plan, unsigned volume, unsigned fold, unsigned read) {
  const auto ordered = [](const fsla::plan::CarryTraversal& side) {
    unsigned result = 0;
    for (int i = 0; i < Depth; ++i)
      result |= unsigned(std::countr_zero(side.extent[side.order[i]])) << (8 * i);
    return result;
  };
  const auto r =
      fsla::plan::carry_route<Depth, Share>(volume, ordered(plan.fold), ordered(plan.read));
  const auto n = std::min(2u * Share, fold);
  constexpr unsigned banks = 128 / Share;
  const auto intervals = (volume + banks * n - 1) / (banks * n);
  const unsigned workers = intervals < 4 ? 2 : 4;
  if (r.volume != volume || r.fold != fold || r.read != read || r.fragment != n || r.banks != banks
      || r.workers != workers || r.end > CarryBlock::kRequiredBytes || !std::has_single_bit(r.split)
      || r.split > n / 2 || r.band > read || r.band < 16)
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
  unsigned end = CarryBlock::kFixedBytes + 4 * sizeof(fsla::carry::WorkerScratch);
  if (end != 118 * 1024 || r.split != std::max(8u, r.span() / 2)) return false;
  using Expansion = fsla::carry::Expansion<Depth, Share>;
  if (r.span() > Expansion::kMaxSpan || r.split > 16 * Expansion::kVectors) return false;
  const auto span = std::max(8u, n * banks / 4);
  const auto fp = 64 * pitch(plan.fold, span);
  const auto rp = std::max(4096u, 128u * pitch(plan.read, r.band));
  const auto panel = n == 128 ? 32 * banks * n : 128 * n;
  if (r.span() != span || fp != r.fold_pitch || rp != r.read_pitch || r.panel_bytes != panel)
    return false;
  constexpr unsigned budget = 106 * 1024;
  constexpr auto image = fsla::plan::CarryShapeLayout<Share>::kImageBytes;
  const unsigned fold_depth = std::min(6u, image / (2 * fp));
  const unsigned read_depth = std::min(6u, budget / (2 * rp));
  if (fold_depth != r.stages(fp, image) || read_depth != r.read_stages()) return false;
  for (unsigned t = 0; t < 2; ++t) {
    for (unsigned q = 0; q < 4; ++q) {
      const auto k = t * 4 + q;
      if (r.landing(t, q, fp, fold_depth) != k * (fp / 4) * fold_depth
          || r.landing(t, q, rp, read_depth) != k * (rp / 4) * read_depth)
        return false;
    }
  }
  end += std::max(4 * panel, 2 * read_depth * rp);
  if (banks == 2
      && (8 * pitch(plan.fold, n) > fp / 4
          || !projections<Depth, false, Share, 8>(plan, volume, fold, n)))
    return false;
  return end == r.end && projections<Depth, false, Share>(plan, volume, fold, span)
         && projections<Depth, true, Share>(plan, volume, read, r.band);
}

template <int Depth>
bool shapes(CarryPlan& plan, int axis = 0, unsigned volume = 1) {
  if (axis == Depth) {
    //: Traverse the same box in opposite orders. Both leading levels must span a line.
    if (plan.fold_box[0] < 16 || plan.fold_box[Depth - 1] < 16) return true;
    for (int i = 0; i < Depth; ++i) {
      plan.read_box[i] = plan.fold_box[i];
      plan.fold.order[i] = i;
      plan.read.order[i] = Depth - 1 - i;
    }
    const auto map =
        fsla::carry::StateMap::of<Depth>(plan, [](unsigned n) { return std::countr_zero(n); });
    plan.group = 1;
    for (unsigned x = 0; x < volume; ++x) {
      unsigned y = 0, left = x;
      for (int i = 0; i < Depth; ++i) {
        y = y * plan.fold_box[i] + left % plan.fold_box[i];
        left /= plan.fold_box[i];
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
          left /= plan.fold.extent[i] = std::min<unsigned>(left, plan.fold_box[i]);
          right /= plan.read.extent[j] = std::min<unsigned>(right, plan.fold_box[j]);
        }
        if (volume <= 512 && !valid<Depth, 64>(plan, volume, f, r)) return false;
        if (!valid<Depth>(plan, volume, f, r)) {
          std::fprintf(stderr, "depth=%d volume=%u fold=%u read=%u\n", Depth, volume, f, r);
          return false;
        }
      }
    }
    return true;
  }
  for (unsigned w = 1; w <= 256 && w * volume <= CarryBlock::kVolume; w *= 2) {
    plan.fold_box[axis] = w;
    if (!shapes<Depth>(plan, axis + 1, volume * w)) return false;
  }
  return true;
}

bool widths() {
  CarryPlan plan{};
  return shapes<1>(plan) && shapes<2>(plan) && shapes<3>(plan) && shapes<4>(plan);
}

namespace bw = fsla::carry;

//: For each bundle pair, the projected key is equal exactly when every
//: scalar column can be reused. Vary the axis boundaries.
bool common_columns() {
  for (unsigned a = 0; a <= 6; ++a)
    for (unsigned b = a; b <= 6; ++b)
      for (unsigned c = b; c <= 6; ++c) {
        bw::MaskBox box{};
        const unsigned bits[] = {0, a, b, c, 6};
        for (unsigned i = 0; i < 4; ++i) {
          box.tile_shift |= bits[i] << (8 * i);
          box.column_mask |= ((1u << (bits[i + 1] - bits[i])) - 1) << (8 * i);
        }
        for (unsigned width : {1u, 2u, 4u}) {
          const auto key = box.common_bits<4>(width);
          for (unsigned first = 0; first < 64; first += width)
            for (unsigned next = first; next < 64; next += width) {
              bool same = true;
              for (unsigned i = 0; i < 4; ++i)
                if (!box.varying_bits(i, width))
                  same &= box.column(i, first) == box.column(i, next);
              if (same != (((first ^ next) & key) == 0)) return false;
            }
        }
      }
  return true;
}

bool origins() {
  CarryPlan plan{};
  plan.group = 1;
  plan.read_box[0] = plan.fold_box[0] = 64;
  plan.read_box[1] = plan.fold_box[1] = 16;
  plan.fold.order[1] = plan.read.order[0] = 1;
  plan.fold.extent[0] = plan.read.extent[1] = 16;
  plan.fold.extent[1] = plan.read.extent[0] = 2;
  bw::blackwell::ScheduleInputs args{};
  args.widths[0] = 256;
  args.widths[1] = 128;
  const auto log = [](unsigned n) { return unsigned(std::countr_zero(n)); };
  for (unsigned block = 0; block < 192; ++block) {
    const auto w = bw::MaskBox::at<2, false>(args, plan, block, log);
    const auto r = bw::MaskBox::at<2, true>(args, plan, block, log);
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

template <unsigned Rows>
bool boundaries() {
  for (unsigned workers : {2u, 4u}) {
    using Stripe = bw::ReadStripe<Rows>;
    for (unsigned tiles = 1; tiles <= 64; tiles *= 2)
      for (unsigned terms = 1; terms <= 16; ++terms)
        for (unsigned n : {0, 1, 127, 128, 129, 257, 4095, 4096}) {
          const auto count = Stripe::count(n);
          std::vector<unsigned> seen(tiles * terms * count);
          for (unsigned s = 0; s < workers; ++s) {
            const auto a = bw::ReadAssignment::of(tiles, terms, s, workers);
            if (!a.width || !a.parts || !a.step || a.first % a.width) return false;
            for (unsigned i = a.first; i < tiles * terms; i += a.step) {
              if (i / tiles != (i + a.width - 1) / tiles) return false;
              for (unsigned b = 0; b < a.width; ++b) {
                const auto tile = (i + b) % tiles;
                const auto end = a.end(count);
                const auto length = std::min(n, end * Rows);
                for (unsigned k = a.start(count); k < end;) {
                  const auto run = n == CarryBlock::kWindow ? Stripe::identity(tile, k, end)
                                                            : Stripe::clip(tile, length, 0, end, k);
                  const auto v = bw::ReadRun::decode(run.encode());
                  const unsigned ref = n == CarryBlock::kWindow
                                           ? bw::InstructionBatch::kPackets + k * Stripe::kPackets
                                           : 0;
                  if (v.tile != tile || v.ref != ref || !v.repeats || v.repeats > bw::kReadRepeats
                      || k + v.repeats > end || v.last != run.last || v.repeats != run.repeats
                      || v.last != (k + v.repeats == end ? 1 + (length - 1) % Rows : Rows))
                    return false;
                  for (unsigned j = 0; j < v.repeats; ++j, ++k)
                    if (k >= count || ++seen[(i + b) * count + k] != 1) return false;
                }
              }
            }
          }
          if (std::count(seen.begin(), seen.end(), 1u) != seen.size()) return false;
        }
  }
  for (unsigned tokens = 1; tokens <= 8193; ++tokens) {
    bw::blackwell::ScheduleInputs args{};
    args.tokens = tokens;
    unsigned total = 0;
    for (unsigned w = 0; w <= args.words(); ++w) {
      const auto mask = bw::blackwell::MaskLimit{tokens}.valid_bits(w);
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

//: The two halves of physical K share the value packet. Check every coefficient
//: row, scale, octet and store bank against that packet, including empty tails.
bool paired_rows() {
  for (unsigned count = 0; count <= 16; ++count) {
    for (unsigned part = 0; part < 2; ++part) {
      const auto pair = bw::FoldPartition::of(2, part, false);
      const auto box = bw::FoldPartition::of(2, part, true);
      if (pair.rows(count) != (count + 1 - part) / 2 || box.rows(count) != count) return false;
      for (unsigned lane = 0; lane < 32; ++lane) {
        const auto k = pair.k(lane);
        const auto ordinal = bw::FoldPacket::position(k);
        const auto supplier = bw::FoldPacket::owner(k);
        if (ordinal != 2 * (lane % 8) + part || pair.row(lane) != lane % 8
            || !pair.supplies(supplier) || supplier / 4 != pair.row(lane)
            || bw::FoldLane::at(supplier, 0, 32).scale != ordinal
            || (pair.row(lane) < pair.rows(count)) != (ordinal < count) || box.k(lane) != lane % 16
            || pair.supplies(lane) != (lane % 4 == part))
          return false;
      }
    }
  }
  for (unsigned n : {16u, 32u, 64u, 128u}) {
    const unsigned span = n / 2;
    for (unsigned lead = 16; lead <= n; lead *= 2) {
      const auto cut = fsla::plan::fold_split(span);
      const auto length = bw::FoldTiles::octets(lead, cut);
      //: Phase entry uses the ordinary projection even for a later paired run.
      const auto normal = std::min(lead, span);
      if (length != std::min(lead, cut) / 8 || length != bw::FoldTiles::octets(normal, cut))
        return false;
      for (unsigned lane = 0; lane < 32; ++lane)
        if (bw::FoldPartition::expand_lane(lane, normal, cut)
            != bw::FoldPartition::expand_lane(lane, lead, cut))
          return false;
      std::vector<unsigned> seen(4 * n);
      for (unsigned rank = 0; rank < 4; ++rank) {
        const auto pair = bw::FoldPartition::of(2, rank / 2, false);
        for (unsigned i = 0; i < std::max(1u, span / 16); ++i) {
          for (unsigned start = 0; start < (span < 16 ? 16 : 32); start += 8) {
            unsigned mask = 0;
            for (unsigned lane = start; lane < start + 8; ++lane) {
              const auto row = bw::FoldPartition::expand_lane(lane, lead, cut);
              const auto k = pair.k(row);
              const auto leaf = pair.leaf(row, span, cut) + i / length * lead
                                + (8 * (i % length) ^ bw::FoldTiles::rotation(k, length));
              const auto line = bw::FoldTiles::line(leaf, k, rank % 2);
              if (leaf >= n || line >= seen.size() || ++seen[line] != 1) return false;
              mask |= 1u << (line % 8);
            }
            if (mask != 255) return false;
          }
        }
      }
      for (auto visits : seen)
        if (visits != 1) return false;
    }
  }
  return true;
}

//: A 32-leaf lane holds two 16-byte digit vectors. Recover the physical
//: line of each from its leaf index, including the local arena displacement.
template <unsigned Share>
bool panel_vectors() {
  using Shape = fsla::plan::CarryShapeLayout<Share>;
  constexpr unsigned axes = (4u << 8) | 5u;
  constexpr auto route = fsla::plan::deposit_route<2, Share>(Shape::kVolume, axes, axes);
  constexpr auto octets = bw::FoldTiles::octets(32, route.split);
  static_assert(octets == 4);
  for (unsigned rank = 0; rank < CarryBlock::kMaxCluster; ++rank)
    for (unsigned origin : {0u, 128u, 1024u, 1536u})
      for (unsigned team = 0; team < CarryBlock::kReadTeams; ++team)
        for (unsigned bank = 0; bank < route.banks; ++bank)
          for (unsigned leaf = 0; leaf < route.fragment; leaf += 32)
            for (unsigned k = 0; k < 16; ++k) {
              const auto start = (rank << 24) + origin + CarryBlock::kOperandBase
                                 + 2 * team * route.panel_bytes + (bank / 2) * route.fragment * 64;
              bw::Expansion<2, Share> ex{};
              ex.dst = start + 16 * bw::FoldTiles::line(leaf, k, bank);
              ex.rotation = bw::FoldTiles::rotation(k, octets);
              for (unsigned slot = 0; slot < 2; ++slot) {
                const auto dst = ex.panel_vectors(slot * route.panel_bytes);
                const auto base = start + slot * route.panel_bytes;
                const auto lo = base + 16 * bw::FoldTiles::line(leaf, k, bank);
                const auto hi = base + 16 * bw::FoldTiles::line(leaf + 16, k, bank);
                const bool upper = k % 4 == 1 || k % 4 == 2;
                if (dst.first != (upper ? hi : lo) || dst.second != (upper ? lo : hi)) return false;
              }
            }
  return true;
}

bool panel_coverage() {
  for (unsigned n = 16; n <= 128; n *= 2) {
    for (unsigned width = 16; width <= n; width *= 2) {
      const unsigned split = fsla::plan::fold_split(n);
      const auto length = bw::FoldTiles::octets(width, split);
      std::vector<unsigned> seen(8 * n);
      for (unsigned q = 0; q < 4; ++q) {
        for (unsigned j = 0; j < n / 16; ++j) {
          for (unsigned first = 0; first < 32; first += 8) {
            unsigned banks = 0;
            for (unsigned lane = first; lane < first + 8; ++lane) {
              const auto row = bw::FoldPartition::expand_lane(lane, width, split);
              const unsigned k = row % 16;
              const auto delta =
                  (j / length) * width + ((8 * (j % length)) ^ bw::FoldTiles::rotation(k, length));
              const auto leaf = delta + (row / 16) * split;
              if (leaf >= n || leaf % 8 || bool(leaf & split) != bool(row / 16)) return false;
              const unsigned line = bw::FoldTiles::line(leaf, k, q);
              if (16 * line != 16 * bw::FoldTiles::line((row / 16) * split, k, q) + 64 * delta)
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

//: Each source scalar is captured once, including clipped boxes and split N128 ranges.
template <unsigned Share>
bool publication() {
  constexpr unsigned banks = 128 / Share;
  for (unsigned volume = 16; volume <= 32768 / Share; volume *= 2)
    for (unsigned n = 16; n <= std::min(volume, 2u * Share); n *= 2) {
      const unsigned intervals = (volume + n * banks - 1) / (n * banks);
      const unsigned workers = intervals < 4 ? 2 : 4;
      std::vector<unsigned> values(volume * Share), mass(volume);
      for (unsigned t = 0; t < 4; ++t) {
        const auto range = bw::PublicationRange::of(n, t);
        if (range.offset + range.count > n || range.count % 8) return false;
        for (unsigned rank = 0; rank < 4; ++rank)
          for (unsigned lane = 0; lane < 32; ++lane) {
            const auto ch = bw::StateMap::channel(lane) + 32 * (rank / banks);
            for (unsigned j = range.first; j < intervals; j += 4) {
              if (j % workers != t % workers) return false;
              for (unsigned k = 0; k < range.count; ++k) {
                const auto leaf = (j * banks + rank % banks) * n + range.offset + k;
                if (leaf < volume && ++values.at(leaf * Share + ch) != 1) return false;
              }
            }
            for (unsigned col = 0; col < 8; ++col) {
              auto cell = bw::MassCell::at(n, t, rank, lane, col, banks);
              if (!cell.owner || cell.leaf >= volume) continue;
              if (cell.leaf / (banks * n) % 4 != t || ++mass.at(cell.leaf) != 1) return false;
            }
          }
      }
      if (std::count(values.begin(), values.end(), 1u) != values.size()
          || std::count(mass.begin(), mass.end(), 1u) != volume)
        return false;
    }
  return true;
}

//: A saved prefix must survive a faster digit changing or becoming
//: zero. Recompute the reference from the seed at every position.
bool prefix_lifetime() {
  for (unsigned fast : {1u, 2u, 4u, 8u})
    for (unsigned middle : {1u, 2u, 4u, 8u}) {
      if (fast * middle > 8) continue;
      bw::DigitSource levels[3]{};
      levels[2].shift = 4;
      levels[1].shift = std::countr_zero(16 * fast);
      levels[0].shift = std::countr_zero(16 * fast * middle);
      for (unsigned extent : {16u, 32u, 64u, 128u, 256u, 512u}) {
        bw::DigitPrefix<4> prefix{};
        prefix.bind(levels);
        unsigned uses[3]{};
        for (unsigned offset = 0; offset < extent; offset += 16) {
          const auto digit = [&](int i) {
            const auto index = offset >> levels[i].shift;
            return float(index % 3 == 1 ? 0 : 255 - 3 * i - index);
          };
          const auto counted = [&](int i) {
            ++uses[i];
            return digit(i);
          };
          const float seed = -0.312345f;
          const auto got = prefix.product((offset & 16) ? 16 : offset, seed, counted);
          const auto expected = seed * digit(0) * digit(1) * digit(2);
          if (got != expected) return false;
        }
        for (unsigned i = 0; i < 3; ++i)
          if (uses[i] != std::max(1u, extent >> levels[i].shift)) return false;
      }
    }
  return true;
}

//: Exercise each physical level as the fastest digit and successive
//: splits across two and three outside axes, including repeated bands.
bool product_order() {
  std::array<unsigned, 4> axes{0, 1, 2, 3};
  do {
    for (const auto& widths :
         {std::array<unsigned, 4>{16, 8, 1, 1}, std::array<unsigned, 4>{16, 2, 2, 2},
          std::array<unsigned, 4>{16, 4, 1, 2}, std::array<unsigned, 4>{64, 2, 1, 1}}) {
      CarryPlan plan{};
      plan.group = 1;
      for (unsigned i = 0; i < 4; i++) {
        auto a = axes[i];
        plan.fold.order[i] = plan.read.order[i] = a;
        plan.fold_box[a] = plan.read_box[a] = plan.fold.extent[a] = plan.read.extent[a] = widths[i];
      }
      for (unsigned size = 16; size <= 128; size *= 2) {
        if (!projections<4, true>(plan, 128, 128, size)
            || !projections<4, false>(plan, 128, 128, size)
            || !projections<4, false, 64, 8>(plan, 128, 128, size))
          return false;
      }
    }
  } while (std::next_permutation(axes.begin(), axes.end()));
  return true;
}

bool delivery() {
  if (sizeof(bw::WorkerScratch) != 1536 || sizeof(bw::PhaseRecord) != 32
      || offsetof(bw::WorkerScratch, next) != 256 || sizeof(bw::Page) != 1184)
    return false;
  for (unsigned wave = 0; wave < 4; ++wave) {
    for (unsigned half = 0; half < 2; ++half) {
      std::array<unsigned, 32> banks{};
      for (unsigned i = 0; i < 8; ++i)
        for (unsigned j = 0; j < 4; ++j) {
          const unsigned col = 8 * wave + i;
          const auto word = bw::TokenPayload::word(col, 4 * half + j);
          if (word != 4 * bw::TokenPayload::line(col, half) + j || banks[word % 32]++) return false;
        }
    }
  }
  for (unsigned banks : {1u, 2u, 4u})
    for (unsigned fan = 0; fan <= 6; ++fan)
      for (unsigned rank = 0; rank < 4; ++rank) {
        const auto layout = bw::FoldPackets::of({0, fan, banks}, rank);
        const unsigned lists = std::max(1u, banks >> fan);
        for (unsigned i = 0; i < 32 / lists; ++i) {
          const auto col = layout.packet(i);
          if (col != i * lists + ((rank % banks) >> fan)) return false;
          for (unsigned p = 0; p < 8; ++p)
            if (4 * bw::TokenPayload::word(col, p) != 32 * col + ((4 * p) ^ ((col << 2) & 16)))
              return false;
        }
      }
  //: Every quarter reads only its own packed pairs, including short final stripes.
  for (unsigned rows : {16u, 32u})
    for (unsigned start = 0; start + rows / 16 <= 32; ++start) {
      std::array<bool, 32> used{};
      for (unsigned p = 0; p < rows; p += 2) {
        const unsigned word = bw::TokenPayload::word(start + p / 16, (p / 2) & 7);
        if (word >= 256 || used[word % 32]) return false;
        used[word % 32] = true;
      }
    }
  //: Four ranks may release independently, including on close. Neither
  //: slot can be reused before every reader has advanced.
  constexpr auto a = offsetof(bw::blackwell::CarryPrefix, ring);
  constexpr auto b = CarryBlock::kFixedBytes + offsetof(bw::WorkerScratch, next);
  constexpr auto init = bw::PageCursor::bind(a, b);
  auto producer = init;
  bw::PageCursor reader[4]{init, init, init, init};
  for (unsigned t = 0; t < 4; ++t) {
    unsigned first = a + t * sizeof(bw::Page), second = b + t * sizeof(bw::WorkerScratch);
    //: Compare the packed reader to the producer at shifted arena origins.
    for (unsigned offset : {0u, 128u, 1024u, 0x1000400u}) {
      auto reader = bw::blackwell::PagePair::bind(first, second, t / 2);
      auto writer = bw::PageCursor::bind(offset + first, offset + second);
      for (unsigned epoch = 0; epoch < 128; ++epoch) {
        if (reader.address(offset) != writer.base || reader.parity() != writer.visit.parity()
            || reader.stream() != (t & 2))
          return false;
        reader.advance();
        writer.advance();
      }
    }
    auto port = bw::PageCursor::bind(first, second);
    for (unsigned v = 0; v < 128; ++v) {
      const unsigned base = v % 2 ? second : first;
      if (port.base != base || port.payload() != base + 144
          || bw::Page::ready(port.base) != base + 1168 || bw::Page::free(port.base) != base + 1176
          || port.visit.parity() != v / 2 % 2)
        return false;
      port.advance();
    }
  }
  unsigned produced = 0, consumed[4]{}, credit[2]{}, generation[2]{};
  std::mt19937 rng(591);
  while (produced < 521 || credit[0] || credit[1]) {
    const auto slot = producer.visit.stage();
    if (produced < 521 && !credit[slot]) {
      if (slot != produced % 2 || producer.visit.parity() != produced / 2 % 2) return false;
      generation[slot] = produced++;
      credit[slot] = 4;
      producer.advance();
    } else {
      unsigned q = rng() % 4;
      for (unsigned j = 0; j < 4 && consumed[q] == produced; ++j) q = (q + 1) % 4;
      auto& r = reader[q];
      const auto pos = r.visit.stage();
      if (!credit[pos] || generation[pos] != consumed[q] || r.visit.parity() != consumed[q] / 2 % 2)
        return false;
      ++consumed[q];
      --credit[pos];
      r.advance();
    }
  }
  return true;
}

bool fold_runs() {
  for (unsigned banks : {2u, 4u})
    for (unsigned volume = 16; volume <= 256 * banks; volume *= 2)
      for (unsigned f = 16; f <= volume; f *= 2) {
        const unsigned n = std::min(f, 256u / banks);
        const bw::FoldGeometry g{volume / n, unsigned(std::countr_zero(f / n)), banks};
        unsigned fragments = 0;
        for (unsigned d = 0; d < g.destinations(); ++d) {
          for (unsigned length : {1, 15, 16, 17, 127, 128, 129, 4095, 4096}) {
            const auto rounds = (length + 15) / 16;
            for (unsigned at = 0; at < rounds;) {
              unsigned span = length == 4096 ? rounds : std::min(32 / g.lists(), rounds - at);
              const bw::FoldRun run{d, at, span, length | (length << 16), 4096u << 16};
              const auto copy = bw::FoldRun::decode(run.encode(11));
              if (copy.destination != d || copy.first != at || copy.rounds != span
                  || copy.length(0) != length || copy.length(1) != length || copy.length(2)
                  || copy.length(3) != 4096)
                return false;
              for (unsigned b = 0; b < banks && d * banks + b < g.fragments; ++b) {
                if (g.list(d, b) != (banks * d + b) * n / f) return false;
                for (unsigned k = 0; length != 4096 && k < span; ++k)
                  if (bw::FoldPackets::of(g, b).packet(k) >= 32
                      || bw::FoldPackets::of(g, b).packet(k) != k * g.lists() + b * n / f)
                    return false;
              }
              at += span;
            }
          }
          fragments += std::min(banks, g.fragments - banks * d);
        }
        if (fragments * n != volume) return false;
      }
  return true;
}

template <unsigned Share>
bool tensor_slots() {
  using Tiles = bw::FoldTiles;
  std::array<bool, Tiles::kColumns> used{};
  const auto reserve = [&](unsigned begin, unsigned size) {
    if (begin % 8 || begin + size > used.size()) return false;
    for (unsigned i = begin; i < begin + size; ++i) {
      if (used[i]) return false;
      used[i] = true;
    }
    return true;
  };
  for (unsigned workers : {2u, 4u}) {
    for (unsigned cap = 1; cap <= 216 / (16 * workers); ++cap) {
      used.fill(false);
      if (!reserve(0, 264)) return false;
      for (unsigned t = 0; t < 4; ++t)
        if (!reserve(Tiles::mass_column(t), 8)) return false;
      for (unsigned t = 0; t < workers; ++t) {
        const auto start = Tiles::input(t * cap);
        for (unsigned i = 0; i < 2 * cap; ++i)
          if (!reserve(start + 8 * i, 8)) return false;
      }
    }
  }
  used.fill(false);
  if (!reserve(0, 264)) return false;
  for (unsigned group = 0; group < 4; ++group)
    if (!reserve(Tiles::mass_column(group), 8)) return false;
  for (unsigned team = 0; team < 2; ++team) {
    if (Tiles::read_input(team) != 264 + 32 * team
        || !reserve(Tiles::read_input(team), Tiles::kReadColumns))
      return false;
    if (!reserve(Tiles::partial_column(team, Share), Share + 8)) return false;
  }
  return true;
}

template <unsigned Share>
bool mass_layout() {
  constexpr auto banks = 128 / Share;
  constexpr auto leaves = banks * 256;
  for (unsigned n = 16; n <= 128; n *= 2) {
    std::array<unsigned, leaves> seen{};
    std::array<bool, 4 * 128 * 8> occupied{};
    for (unsigned t = 0; t < 4; ++t)
      for (unsigned q = 0; q < 4; ++q)
        for (unsigned lane = 0; lane < 32; ++lane)
          for (unsigned c = 0; c < 8; ++c) {
            const auto slot = bw::MassCell::at(n, t, q, lane, c, banks);
            if (!slot.owner || slot.leaf >= seen.size()) continue;
            const unsigned x = slot.leaf;
            const unsigned bank = x / n % banks, d = x / (banks * n);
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
    if (std::count(seen.begin(), seen.end(), 1u) != leaves) return false;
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

//: Decode the MN-major descriptor independently of the publishing addresses.
template <unsigned Share>
bool read_image() {
  using Shape = fsla::plan::CarryShapeLayout<Share>;
  constexpr unsigned lines = Share / 8;
  using Image = bw::blackwell::ReadImage<Share>;
  for (unsigned tile = 16; tile <= Shape::kVolume; tile *= 2) {
    const auto span = std::min(tile, Shape::kSegment);
    for (unsigned band = 16; band <= std::min(128u, tile); band *= 2) {
      const auto step = 16 * bw::FoldTiles::read_steps(band);
      if (step != std::min(64u, band) || step / 2 > bw::FoldTiles::kReadColumns) return false;
      for (unsigned base = 0; base < Shape::kVolume; base += tile) {
        auto cursor = Image::seed(base / span, span);
        for (unsigned k = 0; k < tile; k += step) {
          if (k / band != (k + step - 1) / band) return false;
          for (unsigned half = 0; half < step; half += 16) {
            const auto at = base + k + half;
            const auto expected = Image::seed(at / span, span) + lines * (at % span);
            if (cursor + lines * half != expected) return false;
          }
          cursor = Image::advance(cursor, k + step, step);
        }
      }
    }
  }
  for (unsigned bits = 4; (1u << bits) <= Shape::kSegment; ++bits) {
    const unsigned span = 1u << bits;
    std::array<bool, Shape::kVolume*(Share + 8)> seen{};
    for (unsigned y = 0; y < Shape::kVolume; ++y) {
      const auto slab = y & ~15u;
      const auto leading = bw::blackwell::ReadImage<Share>::leading(y / span, span);
      const auto seed = bw::blackwell::ReadImage<Share>::seed(y / span, span);
      const auto desc =
          fsla::ops::MatrixDescriptor::mn<2 * Share>(seed + lines * (slab % span), 0, Share).value;
      if (desc != fsla::ops::MatrixDescriptor::mn<2 * Share>(lines * slab, leading, Share).value)
        return false;
      for (unsigned c = 0; c < Share + 8; ++c) {
        unsigned line = (desc & 32767) + (c / Share) * ((desc >> 16) & 32767)
                        + ((y % 16) / 8) * ((desc >> 32) & 16383) + lines * (y % 8)
                        + (c % Share) / 8;
        line ^= (line >> 3) & (lines - 1);
        const unsigned address = 8 * line + c % 8;
        const auto expected = c < Share ? (bw::blackwell::ReadImage<Share>::value(y) ^ (c / 8))
                                        : bw::blackwell::ReadImage<Share>::mass(y, bits);
        if ((desc >> 61) != 128 / Share || line != expected || address >= seen.size()
            || seen[address])
          return false;
        seen[address] = true;
      }
    }
  }
  return true;
}

//: A page can cut the second or later list, or hold several tails.
//: Reconstruct the stripe and packet ranges from the actual encoded record.
template <unsigned Rows, unsigned Repeats = bw::kReadRepeats>
bool run_pages() {
  using Stripe = bw::ReadStripe<Rows, Repeats>;
  constexpr auto stripes = CarryBlock::kWindow / Rows;
  for (unsigned start = 0; start < stripes; ++start) {
    for (unsigned end = start + 1; end <= stripes; ++end) {
      unsigned next = start * Rows;
      for (unsigned at = start; at < end; at += Stripe::kRepeats) {
        const auto run = bw::ReadRun::decode(Stripe::identity(63, at, end).encode());
        if (run.tile != 63 || run.last != Rows || run.repeats != std::min(Repeats, end - at))
          return false;
        for (unsigned i = 0; i < run.repeats; ++i) {
          const auto ref = run.ref + i * Stripe::kPackets;
          const auto row = bw::ReadRows::of(ref, run.last, 0, 0, 0);
          if (!row.implicit || row.id != next) return false;
          next += Rows;
        }
      }
      if (next != end * Rows) return false;
    }
  }
  std::mt19937 rng(6276);
  for (unsigned width : {1u, 2u, 4u}) {
    for (unsigned trial = 0; trial < 2048; ++trial) {
      unsigned sizes[4]{}, seen[4]{}, expected = 0;
      for (unsigned i = 0; i < width; ++i) {
        sizes[i] = rng() % (1024 / width + 1);
        expected += Stripe::count(sizes[i]);
      }
      for (unsigned page = 0; page < expected; page += Stripe::kCapacity) {
        unsigned begin = 0, used = 0, slot = 0;
        for (unsigned i = 0; i < width; ++i) {
          const auto end = begin + Stripe::count(sizes[i]);
          const auto run = Stripe::clip(i, sizes[i], begin, end, page);
          begin = end;
          if (!run.repeats) continue;
          const auto ins = bw::ReadRun::decode(run.encode());
          if (ins.tile != i || ins.ref != used || ins.last > Rows || ins.last == 0
              || ins.repeats > Repeats)
            return false;
          seen[i] += (ins.repeats - 1) * Rows + ins.last;
          used += ins.repeats * Stripe::kPackets;
          for (unsigned word = 0; word < 8; ++word)
            if (bw::InstructionBatch::index(slot, word) >= 32) return false;
          ++slot;
        }
        if (used > 32 || slot > 4 || !slot) return false;
      }
      for (unsigned i = 0; i < width; ++i)
        if (seen[i] != sizes[i]) return false;
    }
  }
  return true;
}

bool read_chunks() {
  for (unsigned width = 8; width <= 128; width += 8) {
    const unsigned share = CarryBlock::share(width);
    std::array<unsigned, 128> channels{};
    for (unsigned slice = 0; slice * share < width; ++slice)
      for (unsigned part = 0; part < share / 32; ++part)
        for (unsigned q = 0; q < 4; ++q)
          for (unsigned lane = 0; lane < 2; ++lane)
            for (unsigned x = 0; x < 4; ++x) {
              const unsigned col = slice * share + 32 * part + 8 * q + 4 * lane + x;
              if (col < width && ++channels[col] != 1) return false;
            }
    if (std::count(channels.begin(), channels.end(), 1u) != width) return false;
  }
  return true;
}

//: Each stream owns only its assigned phases, including empty closes.
bool phases() {
  for (unsigned folders : {2u, 4u})
    for (unsigned fresh : {0u, 1u})
      for (unsigned t = 0; t < 4; ++t) {
        const bw::WindowPhases stream{t, folders, fresh};
        const unsigned step = stream.folds() ? 1 : 2;
        std::vector<unsigned> produced, consumed;
        for (unsigned i = step * fresh; i < 34; i += step) produced.push_back(i ^ 1);
        for (unsigned w = 0; w < 17; ++w) {
          if (stream.reads(w)) consumed.push_back(2 * w + 1);
          if (stream.folds()) consumed.push_back(2 * w);
        }
        if (produced != consumed || consumed.size() != (t < folders ? 34u : 17u) - fresh)
          return false;
      }
  return true;
}

template <int D, unsigned Share>
bool exchange(CarryPlan plan, unsigned group) {
  constexpr unsigned volume = fsla::plan::CarryShapeLayout<Share>::kVolume;
  const auto log = [](unsigned n) { return unsigned(std::countr_zero(n)); };
  plan.group = group;
  const auto map = bw::StateMap::of<D>(plan, log);
  bw::blackwell::ScheduleInputs args{};
  unsigned outside = 1;
  for (int j = 0; j < D; ++j) {
    const auto span = plan.enclosing(j);
    args.widths[j] = topology_width<D>(plan, j);
    outside *= args.widths[j] / span;
  }
  for (unsigned block : {0u, outside - 1, outside, 2 * outside - 1}) {
    std::vector<unsigned> seen(group * volume);
    for (unsigned s = 0; s < group; ++s) {
      const auto f = bw::MaskBox::at<D, false>(args, plan, block * group + s, log);
      if (f.writer != block / outside) return false;
      for (unsigned x = 0; x < volume; ++x) {
        const auto dst = map.template target<D>(x, s);
        if (dst.peer >= group || dst.leaf >= volume || ++seen[dst.peer * volume + dst.leaf] != 1)
          return false;
        const auto r = bw::MaskBox::at<D, true>(args, plan, block * group + dst.peer, log);
        if (r.writer != f.writer) return false;
        unsigned fx = x, rx = dst.leaf, fa = f.origin, ra = r.origin;
        for (int j = 0; j < D; ++j) {
          const auto u = plan.fold.order[j], v = plan.read.order[j];
          fa += (fx % plan.fold_box[u]) << (8 * u);
          fx /= plan.fold_box[u];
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
template <int D, unsigned Share>
bool partitions(unsigned group, unsigned f, unsigned r, std::array<unsigned, D> axes) {
  CarryPlan p{};
  p.group = group;
  for (int i = 0; i < D; ++i) {
    p.fold.order[i] = axes[i];
    p.read.order[i] = axes[D - 1 - i];
    p.fold_box[i] = p.read_box[i] = p.fold.extent[i] = p.read.extent[i] = 1;
  }
  const auto set = [&](auto* dims, unsigned first, unsigned last) {
    dims[axes[0]] = D >= 3 ? std::min(first, 16u) : first;
    if constexpr (D >= 3) dims[axes[1]] = first / dims[axes[0]];
    dims[axes[D - 1]] = D == 4 ? std::min(last, 16u) : last;
    if constexpr (D == 4) dims[axes[D - 2]] = last / dims[axes[D - 1]];
  };
  set(p.fold_box, f, r / group);
  set(p.read_box, f / group, r);
  set(p.fold.extent, f, 1);
  set(p.read.extent, 1, r);
  return valid<D, Share>(p, fsla::plan::CarryShapeLayout<Share>::kVolume, f, r)
         && exchange<D, Share>(p, group);
}

template <unsigned Share>
bool distributed_boxes() {
  constexpr unsigned volume = fsla::plan::CarryShapeLayout<Share>::kVolume;
  for (unsigned group = 2; group <= CarryBlock::kMaxCluster; group *= 2)
    for (unsigned f = 16; f <= 128; f *= 2) {
      const unsigned r = group * volume / f;
      if (r < 16 || r > 256) continue;
      if (!partitions<2, Share>(group, f, r, {0, 1})
          || !partitions<3, Share>(group, f, r, {2, 0, 1})
          || !partitions<4, Share>(group, f, r, {3, 1, 0, 2}))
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
      const auto read =
          MatrixDescriptor::mn<64>(line, bw::blackwell::ReadImage<32>::leading(0, 64), 32);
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
      unsigned at = start * bw::InstructionBatch::kPacket;
      for (unsigned i = 0; i < 256 - start; ++i, at += bw::InstructionBatch::kPacket) {
        const auto pair = bw::FoldPacket::advance(initial, i);
        const unsigned base = at + token;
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
    const auto scaled = bw::blackwell::ScheduleInputs::read_unit(depth);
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

//: Each live channel of each rank-local token receives exactly one vector component.
bool scan_prefixes() {
  for (unsigned n = 0; n <= 32; ++n)
    for (unsigned share : {32u, 64u})
      for (unsigned width = 8; width <= 128; width += 8) {
        std::array<unsigned, 32 * 128> hits{};
        for (unsigned slice = 0; slice < width; slice += share)
          for (unsigned part = 0; part < share; part += 32) {
            const auto start = slice + part;
            if (start >= width) continue;
            const auto groups = std::min(32u, width - start) / 8;
            for (unsigned lane = 0; lane < 32; ++lane) {
              const auto index =
                  fsla::ops::row_prefix_index(groups, lane / 2 < n, 16 + lane / 2 < n);
              if (index > 8) return false;
              if (!index) continue;
              for (unsigned turn = 0; turn <= (index - 1) / 4; ++turn) {
                const unsigned row = turn * 16 + lane / 2;
                for (unsigned j = 0; j <= (index - 1) % 4; ++j) {
                  const auto channel = start + 8 * j + 4 * (lane % 2);
                  if (row >= n || channel + 4 > width) return false;
                  for (unsigned c = 0; c < 4; ++c)
                    if (++hits[row * width + channel + c] != 1) return false;
                }
              }
            }
          }
        for (unsigned i = 0; i < n * width; ++i)
          if (hits[i] != 1) return false;
      }
  return true;
}

bool scan_rows() {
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
            const unsigned src = bw::blackwell::ReadDrain::token(turn, lane);
            if (src < rows.count && lane < 16) ++seen[32 * q + src];
          }
        }
      for (unsigned i = 0; i < 128; ++i)
        if (seen[i] != (i < n)) return false;
    }
  return true;
}

//: Each live channel of each rank-local token receives exactly one vector component.
bool read_prefixes() {
  using Drain = bw::blackwell::ReadDrain;
  for (unsigned n = 0; n <= 32; ++n)
    for (unsigned share : {32u, 64u})
      for (unsigned width = 8; width <= 192; width += 8) {
        std::array<unsigned, 32 * 192> hits{};
        std::array<unsigned, 32> mass{};
        for (unsigned first = 0; first < width; first += share)
          for (unsigned h = 0; h < (n + 15) / 16; ++h)
            for (unsigned lane = 0; lane < 32; ++lane) {
              const auto row = Drain::token(h, lane);
              if (row != 16 * h + lane % 16) return false;
              if (row < n && !first && lane < 16) ++mass[row];
              const auto groups = row < n ? Drain::vectors(first, width, share) : 0;
              if (groups > share / 8) return false;
              for (unsigned g = 0; g < groups; ++g) {
                const auto channel = first + Drain::column(g, lane);
                if (row >= n || channel != first + 8 * g + 4 * (lane / 16) || channel + 4 > width)
                  return false;
                for (unsigned c = 0; c < 4; ++c) ++hits[row * width + channel + c];
              }
            }
        for (unsigned i = 0; i < 32; ++i) {
          if (mass[i] != (i < n)) return false;
          for (unsigned c = 0; c < width; ++c)
            if (hits[i * width + c] != (i < n)) return false;
        }
      }
  return true;
}

bool read_rows() {
  for (unsigned n = 1; n <= 128; ++n)
    for (unsigned team = 0; team < 2; ++team) {
      std::array<unsigned, 128> seen{};
      for (unsigned rank = 0; rank < 4; ++rank)
        for (unsigned lane = 0; lane < 32; ++lane) {
          const unsigned q = rank ^ (2 * team);
          const unsigned i = 32 * q + lane;
          const unsigned lo = 3 * (i & ~1u);
          const auto rows = bw::ReadRows::of(8, n, q, lane, lo | ((lo + 3) << 16));
          if ((lane < rows.count) != (i < n) || rows.id != 3 * i || rows.implicit) return false;
          const auto dense = bw::ReadRows::of(32 + 248, 128, q, lane, 0);
          if (!dense.implicit || dense.count != 32 || dense.id != 3968 + i) return false;
          for (unsigned turn = 0; turn < 2; ++turn) {
            const auto src = bw::blackwell::ReadDrain::token(turn, lane);
            if (src < rows.count && lane < 16) ++seen[32 * q + src];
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

bool scan_geometry() {
  using namespace fsla::carry;
  for (unsigned lines = 1; lines <= 16; lines *= 2)
    for (unsigned h = 1; h <= 16; h *= 2) {
      if (lines * h * 16 > CarryBlock::kVolume) continue;
      const Rectangle rect{lines, h};
      for (unsigned x = 0; x < CarryBlock::kVolume; ++x) {
        const auto y = rect.place(x);
        const auto first = rect.origin(y / (16 * h));
        const auto back = first + (y / 16 % h) * 16 * lines + y % 16;
        if (y >= CarryBlock::kVolume || back != x) return false;
      }
    }
  for (unsigned windows = 1; windows <= 17; ++windows)
    for (bool boundary : {false, true})
      for (unsigned workers : {2u, 4u})
        for (unsigned team = 0; team < 4; ++team) {
          const ScanClock clock{windows, boundary};
          const WindowPhases stream{team, workers, unsigned(!boundary)};
          std::vector<unsigned> phases;
          const auto step = stream.folds() ? 1u : 2u;
          for (auto p = step * !boundary; p < 2 * windows; p += step)
            if (clock.active(p ^ 1)) phases.push_back(p ^ 1);
          std::vector<unsigned> consumed;
          for (unsigned w = 0; w < windows; ++w) {
            if (boundary || w) consumed.push_back(2 * w + 1);
            if (team < workers && (boundary || w + 1 < windows)) consumed.push_back(2 * w);
          }
          if (phases != consumed) return false;
          std::vector<unsigned> reversed;
          for (auto p = step * !boundary; p < 2 * windows; p += step)
            if (clock.active(p ^ 1)) reversed.push_back(clock.position(p, true));
          consumed.clear();
          for (unsigned w = windows; w--;) {
            if (boundary || w + 1 < windows) consumed.push_back(2 * w + 1);
            if (team < workers && (boundary || w)) consumed.push_back(2 * w);
          }
          if (reversed != consumed) return false;
        }
  return true;
}

bool signed_rows() {
  using namespace fsla::carry;
  using namespace fsla::carry::pullback;
  for (unsigned banks : {2u, 4u}) {
    for (unsigned n = 16; n <= 256 / banks; n *= 2) {
      for (unsigned v = n; v <= banks * 256; v *= 2) {
        std::vector<unsigned> covered(2 * v);
        for (unsigned d = 0; d * n * banks < v; ++d)
          for (unsigned q = 0; q < 4; ++q)
            for (unsigned lane = 0; lane < 32; ++lane)
              for (unsigned b = 0; b < banks; ++b)
                for (unsigned half = 0; half < 2; ++half) {
                  const auto cell = SignedCell::at(n, banks, d, q, lane, b, half, v);
                  if (!cell.live) continue;
                  if (cell.leaf >= v || cell.leaf / n != d * banks + b) return false;
                  const auto l = cell.leaf % n;
                  const auto row =
                      n <= 32 ? b / 2 * 2 * n + 16 * (l / 8) + 8 * half + l % 8 : b / 2 * n + l;
                  const auto physical = n == 16 ? 32 * (row / 16) + row % 16 : row;
                  if (physical != 32 * q + lane) return false;
                  ++covered[2 * cell.leaf + half];
                }
        if (std::count(covered.begin(), covered.end(), 1u) != 2 * v) return false;
      }
    }
    for (unsigned b = 0; b < banks; ++b)
      for (unsigned k = 0; k < 16; ++k) {
        const auto row = FoldTiles::line(0, k, b) % 16;
        if (SignedSelector::parity(row) != b % 2
            || 2 * SignedSelector::pair(row) != (FoldPacket::position(k) & ~1u))
          return false;
      }
  }

  for (unsigned g = 0; g < 16; ++g) {
    const FoldRun fold{15, 0, 256, 0x10001000, 0x10001000, g};
    const auto decoded = FoldRun::decode(fold.encode(31));
    if (decoded.term != g || decoded.rounds != 256 || decoded.destination != 15) return false;
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "adjoint") return signed_rows() ? 0 : 19;
  if (argc == 2 && std::string_view(argv[1]) == "scan") return scan_geometry() ? 0 : 18;
  if (!product_order() || !prefix_lifetime()) return 17;
  if (!run_pages<128>() || !run_pages<128, 1>() || !run_pages<128, 3>() || !run_pages<128, 8>()
      || !phases())
    return 16;
  if (!local_descriptors()) return 15;
  if (!read_image<32>() || !read_image<64>() || !read_chunks()) return 12;
  if (!distributed_boxes<32>() || !distributed_boxes<64>()) return 13;
  if (!mass_lanes()) return 14;
  if (!read_coefficients()) return 9;
  if (!tensor_maps()) return 10;
  if (!fold_lanes()) return 11;
  if (!read_rows() || !read_prefixes() || !scan_rows() || !scan_prefixes()) return 7;
  if (!mass_layout<32>() || !mass_layout<64>() || !tensor_slots<32>() || !tensor_slots<64>())
    return 6;
  if (!widths()) return 1;
  if (!schedule()) return 2;
  if (!origins() || !common_columns()) return 3;
  if (!boundaries<128>()) return 4;
  if (!panel_vectors<32>() || !panel_vectors<64>()) return 5;
  if (!paired_rows() || !panel_coverage() || !fold_runs() || !publication<32>()
      || !publication<64>() || !delivery())
    return 5;
  return 0;
}
