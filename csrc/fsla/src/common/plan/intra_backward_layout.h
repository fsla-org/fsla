// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Intra pullback ownership, launch geometry and storage (docs/guides/blackwell/intra-backward.md).
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

#include "plan/carry_layout.h"
#include "plan/intra_layout.h"
#include "plan/token_rows.h"

#if defined(__CUDACC__)
#define FSLA_PULLBACK_FN __host__ __device__
#else
#define FSLA_PULLBACK_FN
#endif

namespace fsla::plan::intra_backward {

using Layout = IntraLayout;

//: FIXED by the contraction. Two FP32 Grams, the score gradient and two BF16 coefficient tiles.
inline constexpr int kRows = Layout::kReadBlock;
inline constexpr int kPanel = 2 * Layout::kStepTokens;
inline constexpr int kTemporary = 3 * kPanel + 2 * (kPanel / 2);
inline constexpr int kPool = Layout::kColumns - kTemporary;
inline constexpr int kPanelsPerBlock = kRows / kPanel;
//: FIXED by the prefill backward descriptor and the resident and streaming stage protocol.
inline constexpr int kTerms = 16;
//: FIXED by the control tile's four vector-stage barrier pairs.
inline constexpr int kMaxDepth = 4;
inline constexpr int kFamilies = 2 * Layout::kMaxLevels + 1;
inline constexpr int kLine = Layout::kCoreLines * Layout::kLineBytes;

FSLA_PULLBACK_FN constexpr int rounded(int value, int unit) {
  return (value + unit - 1) / unit * unit;
}

//: One family repeats the same output subset across consecutive term groups.
struct Stripe {
  int level, targets, term, terms, repeats;
  bool query, value;
  int outputs, slices, swapped, depth;

  FSLA_PULLBACK_FN constexpr bool gram(int i) const { return value || targets != 1 || i != level; }

  FSLA_PULLBACK_FN constexpr int resident() const { return slices - swapped; }

  FSLA_PULLBACK_FN constexpr int columns() const {
    return outputs + Layout::kSliceColumns * (resident() + (swapped ? Layout::kSwapSlots : 0));
  }

  FSLA_PULLBACK_FN constexpr int stages(int owners) const {
    return depth + (!query && owners > 1 ? terms - 1 : 0);
  }
};

struct Run {
  int owners, jobs;
};

//: Every writer and each equal-length window reuse this bounded list.
struct Extent {
  int windows, replicas, blocks, panels, queries, jobs;
  Run runs[kFamilies];
};

//: One CTA starts with the longest owner in its run. Shorter sweeps share its panels.
struct Work {
  int writer, window, stripe, first_term, block, owners, begin, end;

  FSLA_PULLBACK_FN constexpr int active(int panel, bool query) const {
    const int distance = query ? block - panel / kPanelsPerBlock : panel / kPanelsPerBlock - block;
    return distance < owners ? distance + 1 : owners;
  }
};

struct Grid {
  Stripe stripes[kFamilies];
  int queries, families, full_ctas, ctas, shared;
  Extent full, tail;

  //: The change in cumulative query rank interleaves the two orientations.
  template <class Divisors>
  FSLA_PULLBACK_FN constexpr Work work(int id, const Divisors& counts) const {
    const bool last = id >= full_ctas;
    const auto& e = last ? tail : full;
    const int local = last ? id - full_ctas : id;
    const auto& d = last ? counts.tail : counts.full;
    const int rank = d.replicas.quotient(local), replica = local - rank * e.replicas;
    const int writer = d.windows.quotient(replica);
    const int scaled = rank * e.queries;
    const int q = d.jobs.quotient(scaled);
    const bool query = scaled - q * e.jobs + e.queries >= e.jobs;
    int at = query ? q : rank - q;
    int i = query ? 0 : queries;
    while (at >= e.runs[i].jobs) {
      at -= e.runs[i].jobs;
      ++i;
    }
    const auto& s = stripes[i];
    const int cap = e.runs[i].owners;
    const int run = counts.repeats[i].quotient(at);
    const int first = run * cap;
    const int block = query ? e.blocks - 1 - first : first;
    const int past = (block + 1) * kPanelsPerBlock;
    return {writer,
            (last ? full.windows : 0) + (replica - writer * e.windows),
            i,
            s.term + (at - run * s.repeats) * s.terms,
            block,
            cap < e.blocks - first ? cap : e.blocks - first,
            query ? 0 : block * kPanelsPerBlock,
            query && past < e.panels ? past : e.panels};
  }
};

//: Ordinary integer counts suffice inside a window. Replication over the launch is 64-bit.
struct Demand {
  std::int64_t updates, tensor, scalar;

  constexpr void add(Demand cost, std::int64_t visits) {
    updates += visits;
    tensor += cost.tensor * visits;
    scalar += cost.scalar * visits;
  }

  constexpr bool admits(Demand cost, std::int64_t visits) const {
    return visits <= updates && visits * cost.tensor <= tensor && visits * cost.scalar <= scalar;
  }
};

//: FIXED by four private 32x32 FP32 drains, and space for control, zero rows and alignment.
inline constexpr int kDrain = 4 * 32 * 32 * sizeof(float);
inline constexpr int kControl = 4 * kLine;

//: Byte offsets relative to the aligned origin of the shared input stages.
struct Placement {
  int route_bytes, vector_bytes, stages, scale_offset, seed_offset, owner_offset, stream_offset,
      bytes;

  FSLA_PULLBACK_FN constexpr int route(int stage) const { return stage * route_bytes; }

  FSLA_PULLBACK_FN constexpr int owner(int n) const {
    return owner_offset + n * kRows * vector_bytes;
  }

  FSLA_PULLBACK_FN constexpr int stream(int stage) const {
    return stream_offset + stage * kPanel * vector_bytes;
  }
};

struct Shape {
  int widths[Layout::kMaxLevels], levels, terms, channels;

  constexpr int digits(int first, int count) const {
    int width = 0;
    for (int i = first; i < first + count; ++i) width += widths[i];
    return width;
  }

  constexpr Stripe stripe(bool query, int first, int count, bool value = false) const {
    Stripe s{first, count, 0,     query ? 1 : terms,
             1,     query, value, digits(first, count) + (value ? channels : 0),
             0,     0,     0};
    for (int i = 0; i < levels; ++i)
      if (s.gram(i)) s.slices += rounded(widths[i], Layout::kSliceDigits) / Layout::kSliceDigits;
    return s;
  }

  //: Extend only while the complete stripe stays resident. A single oversized level streams.
  constexpr int split(Stripe* dest, bool query) const {
    int n = 0;
    for (int i = 0; i < levels;) {
      auto s = stripe(query, i, 1);
      while (i + s.targets < levels) {
        const auto more = stripe(query, i, s.targets + 1);
        if (more.columns() > kPool) break;
        s = more;
      }
      if (s.columns() > kPool)
        s.swapped = s.slices + Layout::kSwapSlots - (kPool - s.outputs) / Layout::kSliceColumns;
      s.repeats = query ? terms : 1;
      dest[n++] = s;
      i += s.targets;
    }
    if (!query) {
      for (int i = 0; i < n; ++i) {
        auto merged = stripe(false, dest[i].level, dest[i].targets, true);
        if (merged.columns() <= kPool) {
          dest[i] = merged;
          return n;
        }
      }
      dest[n++] = stripe(false, 0, 0, true);
    }
    return n;
  }

  constexpr int query_groups(Stripe* dest) const {
    const auto one = stripe(true, 0, levels);
    const int cap = std::min(terms, kPool / one.columns());
    if (!cap) return split(dest, true);
    dest[0] = one;
    dest[0].terms = cap;
    dest[0].repeats = terms / cap;
    dest[0].outputs *= cap;
    dest[0].slices *= cap;
    const int left = terms % cap;
    if (!left) return 1;
    dest[1] = one;
    dest[1].term = terms - left;
    dest[1].terms = left;
    dest[1].outputs *= left;
    dest[1].slices *= left;
    return 2;
  }

  //: Count tensor work in units of 16-wide BF16 steps and scalar work in half instructions.
  constexpr Demand cost(const Stripe& s) const {
    const int factors = digits(s.level, s.targets);
    const int slices = s.query ? s.slices : s.slices * terms;
    int tensor = slices * Layout::kStepTokens + factors * s.terms;
    if (s.targets) tensor += rounded(channels, Layout::kStepTokens);
    if (s.value) tensor += channels;
    //: FIXED by the level product trees for one through four levels.
    constexpr int kProducts[] = {0, 0, 2, 5, 8};
    int scalar = 0;
    if (s.targets) {
      const int mul = s.targets == 1 && !s.value ? std::max(1, levels - 1) : kProducts[levels];
      scalar = 2 * (s.query + s.terms * (mul + !s.query) + 1) + s.terms * s.targets;
    }
    if (s.value) scalar += 2 * s.terms * (s.targets > 1 ? 2 : levels) + 3;
    return {1, tensor, scalar};
  }

  //: A full vector row is padded only on chip. Narrow raw levels follow whole KiB panels.
  constexpr Placement placement(const Stripe& s, int owners) const {
    const int total = digits(0, levels);
    const int expanded =
        total == levels * Layout::kBlockDigits ? total : digits(s.level, s.targets);
    const int digits_bytes = rounded(kPanel * total, kLine) + kPanel * 2 * expanded;
    const int vector_bytes = 2 * rounded(channels, Layout::kStepTokens);
    const int stages = s.stages(owners);
    const int scalar_words =
        kPanel * (levels + 1) * stages + 2 * (s.query ? kRows * owners : kPanel * s.depth);
    const int metadata = std::max(4 * kLine, rounded(scalar_words * sizeof(float), kLine));
    const int scale = stages * digits_bytes;
    const int seed = scale + kPanel * (levels + 1) * stages * sizeof(float);
    const int owner = scale + metadata;
    const int stream = owner + (s.targets ? owners * kRows * vector_bytes : 0);
    return {digits_bytes, vector_bytes, stages, scale,
            seed,         owner,        stream, stream + s.depth * kPanel * vector_bytes};
  }

  constexpr int shared(const Stripe& s, int owners) const {
    return kDrain + kControl + placement(s, owners).bytes;
  }

  //: Wide swizzled levels precede the narrow half-KiB rows. The expanded planes have eight BF16 columns.
  constexpr int raw(int level) const {
    int bytes = 0;
    for (int i = 0; i < levels; ++i) {
      const bool narrow = widths[i] == Layout::kBlockDigits;
      if ((narrow == (widths[level] == Layout::kBlockDigits)) ? i < level : !narrow)
        bytes += widths[i] * kPanel;
    }
    return bytes;
  }

  constexpr int expanded(const Stripe& s, int level) const {
    const int total = digits(0, levels);
    const int first = total == levels * Layout::kBlockDigits ? 0 : s.level;
    return rounded(kPanel * total, kLine) + kPanel * 2 * digits(first, level - first);
  }
};

constexpr int visits(const Extent& e, int owners, bool query) {
  const int excess = e.blocks * kPanelsPerBlock - e.panels;
  return owners * e.panels - kPanelsPerBlock * owners * (owners - 1) / 2
         + (query ? (owners - 1) * excess : 0);
}

constexpr bool extent(Extent& e, int writers, int windows, int size) {
  if (!windows) return true;
  if (windows > std::numeric_limits<int>::max() / writers) return false;
  e.windows = windows;
  e.replicas = writers * windows;
  e.blocks = (size + kRows - 1) / kRows;
  e.panels = (size + kPanel - 1) / kPanel;
  return true;
}

//: Fit one CTA first. Extra owners never evict resident inputs or shorten the input pipeline.
constexpr Grid fit(const Shape& shape, int tokens, int writers, int window, int sms,
                   std::int64_t budget) {
  Grid grid{};
  if (shape.levels < 1 || shape.levels > Layout::kMaxLevels || shape.terms < 1
      || shape.terms > kTerms || shape.channels < Layout::kMass
      || shape.channels > 2 * Layout::kSliceChannels || shape.channels % Layout::kMass || tokens < 1
      || writers < 1 || window < kRows || window % kRows
      || window > static_cast<int>(CarryBlock::kWindow) || sms < 1)
    return {};
  const auto tile = Layout::kWriteTile;
  const auto physical = padded_rows(tokens, tile);
  if (!token_rows_fit(std::int64_t{writers} * shape.terms, physical)) return {};
  for (int i = 0; i < shape.levels; ++i) {
    const int w = shape.widths[i];
    if (w < Layout::kBlockDigits || w > Layout::kMaxWidth || (w & (w - 1))) return {};
  }
  if (!extent(grid.full, writers, tokens / window, window)
      || !extent(grid.tail, writers, tokens % window != 0, tokens % window))
    return {};

  grid.queries = shape.query_groups(grid.stripes);
  grid.families = grid.queries + shape.split(grid.stripes + grid.queries, false);
  Demand total{};
  std::int64_t jobs = 0;
  for (int i = 0; i < grid.families; ++i) {
    auto& s = grid.stripes[i];
    if (s.resident() < 0 || s.columns() > kPool) return {};
    s.depth = kMaxDepth;
    while (s.depth >= Layout::kLeastDepth && shape.shared(s, 1) > budget) --s.depth;
    if (s.depth < Layout::kLeastDepth) return {};
    for (const auto* e : {&grid.full, &grid.tail}) {
      if (!e->windows) continue;
      const auto copies = std::int64_t{e->replicas} * s.repeats;
      jobs += copies * e->blocks;
      total.add(shape.cost(s), copies * visits(*e, e->blocks, s.query));
    }
  }

  for (auto* e : {&grid.full, &grid.tail}) {
    if (!e->windows) continue;
    for (int i = 0; i < grid.families; ++i) {
      const auto& s = grid.stripes[i];
      const auto price = shape.cost(s);
      int n = s.swapped ? 1 : std::min(e->blocks, kPool / s.columns());
      while (n > 1) {
        const auto saved =
            std::int64_t{e->replicas} * s.repeats * (e->blocks - (e->blocks + n - 1) / n);
        if (jobs - saved >= sms && shape.shared(s, n) <= budget
            && total.admits(price, std::int64_t{sms} * visits(*e, n, s.query))) {
          jobs -= saved;
          break;
        }
        --n;
      }
      const int count = s.repeats * ((e->blocks + n - 1) / n);
      e->runs[i] = {n, count};
      e->jobs += count;
      if (s.query) e->queries += count;
      grid.shared = std::max(grid.shared, shape.shared(s, n));
    }
  }
  if (jobs > std::numeric_limits<int>::max()) return {};
  grid.ctas = static_cast<int>(jobs);
  grid.full_ctas = grid.full.replicas * grid.full.jobs;
  return grid;
}

}  // namespace fsla::plan::intra_backward

#undef FSLA_PULLBACK_FN
