// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The producer's launch decisions: a head's cut into column tiles, each tile's weight runs and the rows a solver
// thread holds (docs/guides/blackwell/producer.md).
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define FSLA_PRODUCE_LAYOUT_FN __host__ __device__
#else
#define FSLA_PRODUCE_LAYOUT_FN
#endif

namespace fsla::plan {

//: FIXED by the schema's mode codes (hardware/kernels/produce/schema.json): a prefill call, and a decode call.
inline constexpr int kProducePrefill = 0, kProduceDecode = 1;

//: A projected row of a head, in the projection's order: a level of the write or an untied level of a read term.
struct ProduceRow {
  std::uint16_t width;   //: its logical width, its columns of the projection
  std::uint16_t column;  //: its first column of its tile
  std::uint16_t source;  //: its first column of the routing weights
  std::uint8_t tile;
  std::uint8_t slot;  //: its first 16-word chunk of a solver thread's held words, or `kInPlace`
};

//: A run of a tile's weight lines out of one weights tensor, landed at a column that is a multiple of 8.
struct ProduceRun {
  std::uint16_t source;   //: its first column of the tensor's head
  std::uint16_t columns;  //: its columns
  std::uint16_t line;     //: the tile column its first line lands at
  std::uint8_t tensor;    //: `kRouting` or `kValues`
  std::uint8_t biased;    //: its columns take the routing bias
};

//: A run of a head's columns: the gain columns where it is the first, whole rows, the value columns where it has them.
struct ProduceTile {
  std::uint16_t first_row, rows;
  std::uint16_t n;       //: the step's N: its columns rounded up to 8
  std::uint16_t values;  //: its first value column, valid where `has_values`
  std::uint8_t runs, held_rows, held_chunks;
  bool has_values;
  ProduceRun run[3];
  //: FIXED by the solver warpgroups' registers a thread (docs/specs/kernels/producer/blackwell.md#registers).
  static constexpr int kChunks = 11;
  std::uint8_t column[kChunks];  //: the first column of each 16-word chunk a thread holds
  //: FIXED by three runs in 32 groups of eight lines: their boxes of 8 << k lines number ten at most.
  static constexpr int kCopies = 10;
  std::uint8_t copies;
  //: A weight copy a stage: its first line (bits 0-7), its tensor map (its tensor times `kBoxes` plus its box, bits
  //: 8-15) and its first source column (bits 16-31).
  std::uint32_t copy[kCopies];
};

struct ProduceLayout {
  //: FIXED by the bundle's routing tiles. Layer prefill requests this many rows for every operand.
  static constexpr int kRowTokens = 64;

  static constexpr std::int64_t tiled_tokens(std::int64_t tokens) {
    return (tokens + kRowTokens - 1) / kRowTokens * kRowTokens;
  }

  //: FIXED by the producer's schema: four levels of the write and of each of sixteen read terms.
  static constexpr int kMaxLevels = 4, kMaxTerms = 16;
  static constexpr int kMaxRows = kMaxLevels * (1 + kMaxTerms), kMaxGains = 1 + kMaxTerms;
  //: FIXED by a tile a row, and one each the gains and the values may need to themselves.
  static constexpr int kMaxTiles = kMaxRows + 2;
  //: FIXED by the tensor step's widest N and by two accumulators in 512 columns of tensor memory.
  static constexpr int kTileColumns = 256;
  //: FIXED by the tensor step's N granule and the eight lines of a swizzle period a weight run starts on.
  static constexpr int kColumnGranule = 8;
  //: FIXED by the boxes of 8 << k lines up to a tile's 256.
  static constexpr int kBoxes = 6;
  //: FIXED by the fields of a tile's copy word: its line and its map a byte each, its column above them.
  static constexpr int kCopyMapShift = 8, kCopyColumnShift = 16;
  //: FIXED by a byte, the copy word's line field and its map field.
  static constexpr std::uint32_t kCopyField = 0xff;
  //: FIXED by a tensor memory load's sixteen words a lane.
  static constexpr int kChunk = 16;
  static constexpr int kChunks = ProduceTile::kChunks;
  static constexpr std::uint8_t kInPlace = 255;
  static constexpr std::uint8_t kRouting = 0, kValues = 1;
  //: FIXED by a stage of 64 of the hidden width as one 128-byte swizzled line an operand row.
  static constexpr int kStageK = 64, kStepK = 16, kLineBytes = 128;
  //: FIXED by a token block's 128 lanes of tensor memory.
  static constexpr int kBlockTokens = 128, kMaxBlocks = 2;
  //: FIXED by the barriers the controls tile declares for the ring.
  static constexpr int kMinRing = 2, kMaxRing = 8;

  int rows, tiles, gains;
  ProduceRow row[kMaxRows];
  ProduceTile tile[kMaxTiles];

  FSLA_PRODUCE_LAYOUT_FN static constexpr int rounded(int columns, int granule = kColumnGranule) {
    return (columns + granule - 1) / granule * granule;
  }

  FSLA_PRODUCE_LAYOUT_FN static constexpr int chunks(int width) {
    return (width + kChunk - 1) / kChunk;
  }

  FSLA_PRODUCE_LAYOUT_FN constexpr int widest() const {
    int n = 0;
    for (int t = 0; t < tiles; ++t) n = tile[t].n > n ? tile[t].n : n;
    return n;
  }

  //: A slot of the ring: each block's hidden-state slice, then the widest tile's weight slice.
  FSLA_PRODUCE_LAYOUT_FN constexpr int slot_bytes(int blocks) const {
    return blocks * kBlockTokens * kLineBytes + widest() * kLineBytes;
  }

  //: The ring of the slots the stages tile takes: the same number ahead for the hidden states and the weights.
  FSLA_PRODUCE_LAYOUT_FN static constexpr int ring(int slots) {
    return slots > kMaxRing ? kMaxRing : slots;
  }

  //: The heads whose CTAs run together: as many as their weights fit half the card's L2, and at least one.
  FSLA_PRODUCE_LAYOUT_FN static constexpr std::int64_t head_group(std::int64_t l2,
                                                                  std::int64_t weights,
                                                                  std::int64_t heads) {
    const std::int64_t fit = l2 / 2 / weights;
    return fit < 1 ? 1 : fit < heads ? fit : heads;
  }

  //: The token blocks a CTA takes at a time: two, which share each weight stage, or one where the call's pairs would
  //: put a CTA on at most half the card's SMs.
  FSLA_PRODUCE_LAYOUT_FN static constexpr std::int64_t blocks_a_step(std::int64_t sms,
                                                                     std::int64_t heads,
                                                                     std::int64_t blocks) {
    const std::int64_t pairs = (blocks + kMaxBlocks - 1) / kMaxBlocks;
    if (blocks < kMaxBlocks || kMaxBlocks * pairs * heads <= sms) return 1;
    return kMaxBlocks;
  }

  //: The runs a sequence's block pairs are split into for one write head, a CTA a run: as many as put a CTA on each
  //: of the card's SMs, at least one and at most a run a pair.
  FSLA_PRODUCE_LAYOUT_FN static constexpr std::int64_t runs(std::int64_t sms, std::int64_t heads,
                                                            std::int64_t pairs) {
    const std::int64_t fit = sms / heads;
    return fit < 1 ? 1 : fit < pairs ? fit : pairs;
  }

  FSLA_PRODUCE_LAYOUT_FN static constexpr int stages(int hidden) {
    return 1 + (hidden - 1) / kStageK;
  }

  //: The cut: the fewest tiles; of those the fewest rows left in tensor memory; of those the narrowest widest tile.
  //: The gain columns lead the first tile and the value columns close one tile. A tile's last 16-word load stays
  //: inside the widest tile's columns.
  FSLA_PRODUCE_LAYOUT_FN static constexpr ProduceLayout cut(const int* widths, int rows, int gains,
                                                            int values) {
    struct Cost {
      int tiles, left, widest;

      constexpr bool better(const Cost& o) const {
        if (tiles != o.tiles) return tiles < o.tiles;
        if (left != o.left) return left < o.left;
        return widest < o.widest;
      }
    };

    constexpr int kNone = 1 << 20;
    const int held = kChunks;
    //: best[i][v][g]: the rows from i on, with the values placed (v) and the gain columns placed (g) or still owed
    Cost best[kMaxRows + 1][2][2] = {};
    int next_row[kMaxRows + 1][2][2] = {};
    bool takes[kMaxRows + 1][2][2] = {};
    for (int g = 1; g >= 0; --g) {
      for (int i = rows; i >= 0; --i) {
        if (g == 0 && i != 0) continue;
        for (int v = 1; v >= 0; --v) {
          if (i == rows && v == 1 && g == 1) continue;  //: nothing left: no tile, no cost
          Cost found{kNone, kNone, kNone};
          int columns = rounded(g ? 0 : gains), reach = columns, used = 0, left = 0;
          for (int j = i; j <= rows && columns <= kTileColumns; ++j) {
            for (int take = 0; take <= 1 - v; ++take) {
              const int first = rounded(columns);
              const int total = take ? first + values : columns;
              const int last = take ? first + chunks(values) * kChunk : reach;
              const Cost& rest = best[j][v | take][1];
              if (total == 0 || total > kTileColumns || last > kTileColumns) continue;
              if (rest.tiles >= kNone) continue;
              const int n = rounded(total);
              const Cost here{rest.tiles + 1, rest.left + left, rest.widest > n ? rest.widest : n};
              if (here.better(found)) {
                found = here;
                next_row[i][v][g] = j;
                takes[i][v][g] = take != 0;
              }
            }
            if (j == rows) break;
            reach = columns + chunks(widths[j]) * kChunk;
            columns += widths[j];
            if (used + chunks(widths[j]) <= held) {
              used += chunks(widths[j]);
            } else {
              ++left;
            }
          }
          best[i][v][g] = found;
        }
      }
    }
    ProduceLayout out{};
    out.rows = rows;
    out.gains = gains;
    int source = 0;
    for (int r = 0; r < rows; ++r) {
      out.row[r].source = static_cast<std::uint16_t>(source);
      source += widths[r];
    }
    int i = 0, v = 0, g = gains > 0 ? 0 : 1;
    while (i < rows || v == 0 || g == 0) {
      const int j = next_row[i][v][g];
      const bool take = takes[i][v][g];
      auto& t = out.tile[out.tiles];
      const int lead = g ? 0 : gains;
      int column = rounded(lead), used = 0;
      t.first_row = static_cast<std::uint16_t>(i);
      t.rows = static_cast<std::uint16_t>(j - i);
      if (lead != 0) {
        t.run[t.runs++] = {static_cast<std::uint16_t>(source), static_cast<std::uint16_t>(lead), 0,
                           kRouting, 0};
      }
      if (j > i) {
        t.run[t.runs++] = {out.row[i].source, 0, static_cast<std::uint16_t>(column), kRouting, 1};
      }
      for (int r = i; r < j; ++r) {
        const bool fits = used + chunks(widths[r]) <= kChunks;
        out.row[r].width = static_cast<std::uint16_t>(widths[r]);
        out.row[r].column = static_cast<std::uint16_t>(column);
        out.row[r].tile = static_cast<std::uint8_t>(out.tiles);
        out.row[r].slot = fits ? static_cast<std::uint8_t>(used) : kInPlace;
        if (fits) {
          for (int j = 0; j < chunks(widths[r]); ++j)
            t.column[used + j] = static_cast<std::uint8_t>(column + j * kChunk);
          used += chunks(widths[r]);
          ++t.held_rows;
        }
        column += widths[r];
        auto& run = t.run[t.runs - 1];
        run.columns = static_cast<std::uint16_t>(run.columns + widths[r]);
      }
      t.held_chunks = static_cast<std::uint8_t>(used);
      t.has_values = take;
      if (take) {
        column = rounded(column);
        t.values = static_cast<std::uint16_t>(column);
        t.run[t.runs++] = {0, static_cast<std::uint16_t>(values),
                           static_cast<std::uint16_t>(column), kValues, 0};
        column += values;
      }
      t.n = static_cast<std::uint16_t>(rounded(column));
      for (int k = 0; k < t.runs; ++k) {
        const std::uint32_t eights =
            static_cast<std::uint32_t>(rounded(t.run[k].columns)) / kColumnGranule;
        std::uint32_t done = 0;
        for (int box = 0; box < kBoxes; ++box) {
          if (((eights >> box) & 1u) == 0) continue;
          const std::uint32_t map = static_cast<std::uint32_t>(t.run[k].tensor) * kBoxes
                                    + static_cast<std::uint32_t>(box);
          t.copy[t.copies++] = (t.run[k].line + done) | (map << kCopyMapShift)
                               | ((t.run[k].source + done) << kCopyColumnShift);
          done += static_cast<std::uint32_t>(kColumnGranule) << box;
        }
      }
      ++out.tiles;
      i = j;
      v |= take ? 1 : 0;
      g = 1;
    }
    return out;
  }
};

namespace produce_layout_proof {

constexpr bool sound(const ProduceLayout& cut, const int* widths, int rows, int gains, int values) {
  using L = ProduceLayout;
  int row = 0, with_values = 0, source = 0;
  for (int t = 0; t < cut.tiles; ++t) {
    const auto& tile = cut.tile[t];
    if (tile.first_row != row || tile.n > L::kTileColumns || tile.n % L::kColumnGranule)
      return false;
    int column = L::rounded(t == 0 ? gains : 0), used = 0, lines = 0;
    for (int r = row; r < row + tile.rows; ++r) {
      const auto& x = cut.row[r];
      if (x.tile != t || x.column != column || x.width != widths[r] || x.source != source)
        return false;
      if (x.slot != L::kInPlace) {
        if (x.slot != used) return false;
        for (int j = 0; j < L::chunks(x.width); ++j)
          if (tile.column[used + j] != column + j * L::kChunk) return false;
        used += L::chunks(x.width);
      }
      if (column + L::chunks(x.width) * L::kChunk > L::kTileColumns) return false;
      column += widths[r];
      source += widths[r];
    }
    if (used > L::kChunks || used != tile.held_chunks) return false;

    if (tile.has_values) {
      column = L::rounded(column);
      if (tile.values != column) return false;
      if (column + L::chunks(values) * L::kChunk > L::kTileColumns) return false;
      column += values;
    }
    if (tile.n != L::rounded(column)) return false;

    for (int k = 0; k < tile.runs; ++k) {
      if (tile.run[k].line % L::kColumnGranule || tile.run[k].line < lines) return false;
      lines = tile.run[k].line + tile.run[k].columns;
    }
    if (lines > tile.n) return false;

    int copied = 0;
    for (int k = 0; k < tile.copies; ++k) {
      const int box =
          static_cast<int>((tile.copy[k] >> L::kCopyMapShift) & L::kCopyField) % L::kBoxes;
      copied += L::kColumnGranule << box;
    }
    if (tile.copies > ProduceTile::kCopies || copied != tile.n) return false;
    with_values += tile.has_values;
    row += tile.rows;
  }
  return row == rows && with_values == 1;
}

//: The registry's representative shapes (docs/specs/kernels/producer/blackwell.md#irreducible-work) and the edges.
constexpr bool representative() {
  using L = ProduceLayout;
  //: FIXED by the registry's representative cells: 64 value channels, four read terms and their five gains.
  constexpr int kValues = 64, kTerms = 4, kGains = 1 + kTerms;
  {
    //: FIXED by the depth-four cell: twenty rows of 16 in two tiles, every row held, the wider tile 208 columns.
    constexpr int kRows = 20, kTiles = 2, kWidest = 208;
    int w[kRows] = {};
    for (auto& x : w) x = L::kChunk;
    const auto cut = L::cut(w, kRows, kGains, kValues);
    if (!sound(cut, w, kRows, kGains, kValues) || cut.tiles != kTiles) return false;
    if (cut.widest() > kWidest) return false;
    if (cut.tile[0].held_rows + cut.tile[1].held_rows != kRows) return false;
  }

  {
    //: FIXED by the depth-three cell: fifteen rows of 32, 64 and 32 in three tiles.
    constexpr int kRows = 15, kTiles = 3;
    int w[kRows] = {32, 64, 32, 32, 64, 32, 32, 64, 32, 32, 64, 32, 32, 64, 32};
    const auto cut = L::cut(w, kRows, kGains, kValues);
    if (!sound(cut, w, kRows, kGains, kValues) || cut.tiles != kTiles) return false;
  }

  {
    //: FIXED by the depth-two cell: ten rows of a whole tile each, the gains and the values a tile before them.
    constexpr int kRows = 10;
    int w[kRows] = {};
    for (auto& x : w) x = L::kTileColumns;
    const auto cut = L::cut(w, kRows, kGains, kValues);
    if (!sound(cut, w, kRows, kGains, kValues) || cut.tiles != kRows + 1) return false;
    if (cut.tile[0].n != L::rounded(kGains) + kValues || !cut.tile[0].has_values) return false;
  }

  {
    //: FIXED by the schema's most rows and gains: 68 rows of 16 fill five tiles.
    constexpr int kTiles = 5;
    int w[L::kMaxRows] = {};
    for (auto& x : w) x = L::kChunk;
    const auto cut = L::cut(w, L::kMaxRows, L::kMaxGains, kValues);
    if (!sound(cut, w, L::kMaxRows, L::kMaxGains, kValues) || cut.tiles != kTiles) return false;
  }

  {
    //: FIXED by the schema's widest call: every row, the gains and 256 value channels a tile of their own.
    constexpr int kWidestValues = L::kTileColumns;
    int w[L::kMaxRows] = {};
    for (auto& x : w) x = L::kTileColumns;
    const auto cut = L::cut(w, L::kMaxRows, L::kMaxGains, kWidestValues);
    if (!sound(cut, w, L::kMaxRows, L::kMaxGains, kWidestValues)) return false;
    if (cut.tiles != L::kMaxTiles) return false;
  }

  {
    //: FIXED by a routing of odd widths: three rows of ten chunks, two gains and 32 value channels in one tile.
    constexpr int kRows = 3, kOddGains = 2, kOddValues = 32;
    int w[kRows] = {12, 100, 20};
    const auto cut = L::cut(w, kRows, kOddGains, kOddValues);
    if (!sound(cut, w, kRows, kOddGains, kOddValues) || cut.tiles != 1) return false;
    if (cut.tile[0].held_rows != kRows) return false;
  }

  {
    //: FIXED by the least call: one row of one digit and two value channels, no gain.
    constexpr int kLeastValues = 2;
    int w[1] = {1};
    const auto cut = L::cut(w, 1, 0, kLeastValues);
    if (!sound(cut, w, 1, 0, kLeastValues) || cut.tiles != 1) return false;
    if (cut.tile[0].n != L::rounded(L::kColumnGranule + kLeastValues)) return false;
  }
  return true;
}

static_assert(representative());

}  // namespace produce_layout_proof
}  // namespace fsla::plan

#undef FSLA_PRODUCE_LAYOUT_FN
