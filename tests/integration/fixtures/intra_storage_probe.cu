// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The intra's placement functions on the host, for every arm's shape: its tenants, its ones and its grid.
#include <algorithm>
#include <cstdio>
#include <utility>
#include <vector>

#include "intra/blackwell/storage.cuh"
#include "intra/blackwell/walk.cuh"

namespace bw = fsla::intra::blackwell;
using Build = fsla::arch::BuildTag<fsla::arch::Build{fsla::arch::kBuiltCc[0]}>;
using Layout = fsla::plan::IntraLayout;

namespace {

using Span = std::pair<long long, long long>;

//: Tenants in [0, end) that share no unit.
bool disjoint(std::vector<Span> spans, long long end) {
  std::sort(spans.begin(), spans.end());
  long long at = 0;
  for (const auto& [first, size] : spans) {
    if (size <= 0 || first < at) return false;
    at = first + size;
  }
  return at <= end;
}

bool tensor_memory(const Layout& l) {
  std::vector<Span> columns{{l.accumulator(), l.channels + Layout::kMass}};
  for (int i = 0; i < l.score_sets() * Layout::kScoreTiles; ++i)
    columns.push_back({l.score(i), Layout::kWriteTile});
  for (int i = 0; i < l.weight_sets(); ++i)
    columns.push_back({l.weights(i), Layout::kWriteTile / 2});
  for (int i = 0; i < l.room(); ++i) columns.push_back({l.slice(i), Layout::kSliceColumns});
  return l.room() > Layout::kSwapSlots && disjoint(columns, Layout::kColumns);
}

//: Both rings of a call, and that a group's slices have a column or a swap slot each.
bool shared_memory(const Layout& l, const int* widths, int terms, long long ring) {
  const auto fit = l.fit(widths, l.levels, terms, {ring});
  int digits = 0, slices = 0;
  for (int i = 0; i < l.levels; ++i) {
    digits += widths[i];
    slices += bw::level_steps(widths[i]);
  }
  if (fit.depth < Layout::kLeastDepth || fit.depth > Layout::kMaxDepth) return false;
  if (fit.groups * fit.in_hand < terms || (fit.groups - 1) * fit.in_hand >= terms) return false;
  if (fit.in_hand * slices - fit.swapped + (fit.swapped ? Layout::kSwapSlots : 0) > l.room())
    return false;
  //: a tile pair's write stages hold every level its terms in hand read
  if (1LL * fit.pair_stages * fit.stage_bytes
      < 1LL * Layout::widened(l.widest) * digits * Layout::kWriteTile)
    return false;
  std::vector<Span> bytes;
  for (int i = 0; i < fit.depth; ++i) {
    const long long at = 1LL * i * l.values_stage();
    for (int s = 0; s < l.value_slices(); ++s)
      bytes.push_back({at + s * Layout::kSliceBytes, Layout::kSliceBytes});
    bytes.push_back({at + l.ones(), Layout::kSliceBytes});
    bytes.push_back({at + l.factors(), Layout::kWriteTile * 4});
  }
  for (int i = 0; i < fit.depth * fit.pair_stages; ++i)
    bytes.push_back({1LL * fit.depth * l.values_stage() + 1LL * i * fit.stage_bytes, fit.stage_bytes});
  return disjoint(bytes, ring);
}

//: The values as the tensor copy lands them, a line's 16-byte chunks exclusive-or its low three bits, the ones as the
//: kernel writes them, and both read back in the tensor step's order.
bool mass_columns(const Layout& l) {
  constexpr int kChunks = Layout::kLineBytes / 16;
  std::vector<int> stage(l.values_stage() / 2, -1);
  const auto place = [](int line, int column) {
    return line * Layout::kLineBytes / 2 + ((column / 8) ^ (line % kChunks)) * 8 + column % 8;
  };
  for (int s = 0; s < l.value_slices(); ++s)
    for (int line = 0; line < Layout::kWriteTile; ++line)
      for (int c = 0; c < Layout::kSliceChannels; ++c) {
        const int channel = s * Layout::kSliceChannels + c;
        int& at = stage[s * Layout::kSliceBytes / 2 + place(line, c)];
        if (at != -1) return false;
        at = channel < l.channels ? 1000 * line + channel + 2 : 0;
      }
  for (int i = 0; i < Layout::kSliceBytes / 2; ++i) stage[l.ones() / 2 + i] = 1;
  if (l.channels % Layout::kSliceChannels)
    for (int line = 0; line < Layout::kWriteTile; ++line)
      for (int i = 0; i < 8; ++i) stage[l.mass_place(line) / 2 + i] = 1;
  for (int line = 0; line < Layout::kWriteTile; ++line)
    for (int c = 0; c < l.channels + Layout::kMass; ++c) {
      const int read = stage[c / Layout::kSliceChannels * Layout::kSliceBytes / 2
                             + place(line, c % Layout::kSliceChannels)];
      if (read != (c < l.channels ? 1000 * line + c + 2 : 1)) return false;
    }
  return true;
}

//: Every read block against every write tile no later than it, of every plane and window, is one CTA's, once.
template <int Window>
bool grid(int tokens, int planes) {
  constexpr int kReads = Window / Layout::kReadBlock;
  const int windows = (tokens + Window - 1) / Window;
  std::vector<int> seen(planes * windows * kReads * kReads * 2);
  for (int block = 0; block < bw::Walk::places<Window>(tokens) * planes; ++block) {
    const auto walk = bw::Walk::open<Window>(tokens, block);
    if (walk.plane < 0 || walk.plane >= planes) return false;
    for (int b = 0; b < 2; ++b)
      for (int tile = 0; tile < walk.tiles[b]; ++tile)
        ++seen[((walk.plane * windows + walk.token / Window) * kReads + (b ? walk.later : walk.sooner))
                   * kReads * 2 + tile];
  }
  for (std::size_t i = 0; i < seen.size(); ++i) {
    const int tile = i % (kReads * 2), read = i / (kReads * 2) % kReads;
    const int window = i / (kReads * 2) / kReads % windows;
    const int left = std::min(tokens - window * Window, Window);
    const bool live = read * Layout::kReadBlock < left && tile * Layout::kWriteTile < left
                      && tile <= 2 * read + 1;
    if (seen[i] != live) return false;
  }
  return true;
}

template <int Channels, int Widest, int Depth>
bool arm() {
  using S = bw::Storage<Build, Channels, Widest, Depth>;
  constexpr Layout l = S::kLayout;
  if (!tensor_memory(l) || !mass_columns(l)) return false;
  constexpr int kWidths[] = {16, 32, 64, 128, 256};
  int shape[Depth]{};
  while (true) {
    int widths[Layout::kMaxLevels]{}, most = 0;
    for (int i = 0; i < Depth; ++i) most = std::max(most, widths[i] = kWidths[shape[i]]);
    if (most == Widest)
      for (int terms = 1; terms <= 40; ++terms)
        if (!shared_memory(l, widths, terms, S::kRingBytes)) return false;
    int i = 0;
    while (i < Depth && ++shape[i] == 5) shape[i++] = 0;
    if (i == Depth) return true;
  }
}

template <int Channels, int Widest>
bool depths() {
  return arm<Channels, Widest, 1>() && arm<Channels, Widest, 2>() && arm<Channels, Widest, 3>()
         && arm<Channels, Widest, 4>();
}

template <int Channels>
bool widths() {
  return depths<Channels, 16>() && depths<Channels, 32>() && depths<Channels, 64>()
         && depths<Channels, 128>() && depths<Channels, 256>();
}

}  // namespace

int main() {
  if (!widths<32>() || !widths<64>() || !widths<96>() || !widths<128>()) return 1;
  for (int tokens : {64, 128, 192, 1024, 4032, 4096, 4160, 8256, 12288})
    if (!grid<4096>(tokens, 6) || !grid<1024>(tokens, 6)) return 2;
  std::puts("verified every arm");
}
