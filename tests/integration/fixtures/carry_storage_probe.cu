// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Exercise the Blackwell placement functions on the host, with a distinct label per physical element.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "carry/blackwell/storage.cuh"
#include "carry_plan/blackwell/geometry.cuh"

namespace bw = fsla::carry::blackwell;
using Build = fsla::arch::BuildTag<fsla::arch::Build{fsla::arch::kBuiltCc[0]}>;

namespace {

template <int Size>
bool generations() {
  bw::Turn<Size> producer{}, consumer{};
  for (unsigned i = 0; i < 1024; ++i) {
    if (producer.index() != static_cast<int>(i % Size) || producer.phase() != (i / Size) % 2
        || producer.first() != (i < Size))
      return false;
    if (i >= Size) {
      if (producer.index() != consumer.index() || producer.phase() == consumer.phase()) return false;
      consumer.advance();
    }
    producer.advance();
  }
  return true;
}

template <int Share>
bool tensor() {
  using T = bw::Tensor<Share>;
  std::vector<int> cells(128 * T::kCapacity, -1);
  auto store = [&](int lane, int base, int width, int key) {
    for (int i = 0; i < width; ++i) {
      int& cell = cells.at((base + i) * 128 + lane);
      if (cell != -1) return false;
      cell = key;
    }
    return true;
  };
  for (int row = 0; row < T::kSlabs * 128; ++row)
    if (!store(T::lane(row), T::state(row), T::kN, row)) return false;
  for (int b = 0; b < 2; ++b)
    for (int row = 0; row < 64; ++row)
      if (!store(T::bank(b, row), T::kOutput, T::kN, b)) return false;
  for (int lane = 0; lane < 128; ++lane) {
    for (int step = 0; step < 8; ++step)
      for (int base : {T::kFold, T::kRead})
        if (!store(lane, base + T::operand(step), 8, step)) return false;
    for (int slab = 0; slab < T::kSlabs; ++slab) {
      const int row = slab * 128 + lane / 32 * 16 + (lane / 16 % 2) * 64 + lane % 16;
      if (cells.at(slab * T::kN * 128 + lane) != row) return false;
    }
  }
  return std::count(cells.begin(), cells.end(), -1) == 128 * (T::kCapacity - T::kColumns);
}

template <int Share>
bool image() {
  using S = bw::Storage<Build, 1, Share>;
  for (int skew = 0; skew < 8; ++skew) {
    std::vector<int> lines(S::kLayout.image_bytes() / 16, -1);
    for (int row = 0; row < S::kLayout.leaves(); ++row) {
      for (int j = 0; j < S::kN / 8; ++j) {
        const int pos = S::image(row, j, skew);
        if (lines.at(pos) != -1) return false;
        lines[pos] = row * S::kN + j * 8;
      }
    }
    for (int first = 0; first < S::kLayout.leaves(); first += 8) {
      for (int col = 0; col < S::kN; col += 8) {
        int banks = 0;
        const int base = first / 16 * (2 * S::kN + 8) + skew + (first / 8 % 2) * (S::kN + 1);
        for (int r = 0; r < 8; ++r) {
          const int index = base + col + r;
          if (lines.at(index) != (first + r) * S::kN + col) return false;
          banks |= 1 << (index % 8);
        }
        if (banks != 255) return false;
      }
    }
  }
  return true;
}

bool allocation_matches(const fsla::plan::CarryLayout& layout, int capacity, int w, int r, int suppliers) {
  const auto result = layout.partition(capacity, w, r, suppliers);
  const int width[] = {layout.writer_bytes(w), layout.writer_bytes(w), layout.reader_bytes(r)};
  int left = capacity - layout.fixed_bytes();
  int batch = 4;
  while (batch && 2 * (batch * suppliers * width[0] + 4 * width[2]) > left) batch /= 2;
  if (result.writer_batch != batch * 16) return false;
  if (!batch) return true;
  const int size[] = {batch, suppliers == 2 ? batch : 0, 4};
  int units[] = {batch * 2, size[1] * 2, 8};
  for (int i = 0; i < 3; ++i) left -= width[i] * units[i];
  while (true) {
    int take = -1;
    for (int i = 0; i < 3; ++i) {
      if (units[i] == 16 * size[i] || left < width[i]) continue;
      if (take < 0 || units[i] * size[take] < units[take] * size[i]) take = i;
    }
    if (take < 0) break;
    ++units[take];
    left -= width[take];
  }
  return result.writer_units[0] == units[0] && result.writer_units[1] == units[1]
         && result.reader_units == units[2] && result.remaining_bytes == left;
}

template <int Depth, int Share>
bool payload() {
  using S = bw::Storage<Build, Depth, Share>;
  using Tiles = typename S::Tiles;
  if (Tiles::template offset<bw::Payload>() != S::kLayout.image_bytes()) return false;
  for (int w = Depth; w <= Depth + 15; ++w)
    for (int r = Depth; r <= Depth + 15; ++r)
      for (int suppliers : {1, 2}) {
        for (int cap = S::kLayout.fixed_bytes(); cap <= S::kCapacity; cap += 509)
          if (!allocation_matches(S::kLayout, cap, w, r, suppliers)) return false;
        if (!allocation_matches(S::kLayout, S::kCapacity, w, r, suppliers)) return false;
        const auto rings = S::kLayout.partition(S::kCapacity, w, r, suppliers);
        if (rings.writer_batch < 16 || rings.reader_units < 8) return false;
        const int units[] = {rings.writer_units[0], rings.writer_units[1], rings.reader_units};
        std::vector<std::pair<int, int>> regions;
        regions.emplace_back(S::ones(rings), S::kValueBytes);
        for (int i = 0; i < 3; ++i) {
          if (!units[i]) continue;
          const auto a = S::stream(rings, w, r, i);
          const int rows = 16 * units[i];
          regions.emplace_back(a.tokens, rows * 4);
          regions.emplace_back(a.routes, rows * (i == 2 ? r : w) * 16);
          if (i == 2) continue;
          if (a.values % (Share * 16) || rows < 2 * rings.writer_batch) return false;
          regions.emplace_back(a.values, rows * Share * 2);
          regions.emplace_back(a.scales, rows * (Depth <= 2 ? Depth : 4) * 4);
        }
        std::sort(regions.begin(), regions.end());
        int end = 0;
        for (const auto& [start, bytes] : regions) {
          if (start != end || start % 16) return false;
          end += bytes;
        }
        if (end + rings.remaining_bytes != Tiles::template kCount<bw::Payload>) return false;
      }
  return true;
}

template <int Share>
bool check() {
  return tensor<Share>() && image<Share>() && payload<1, Share>() && payload<2, Share>()
         && payload<3, Share>() && payload<4, Share>();
}

}  // namespace

bool probabilities() {
  using Table = fsla::carry_plan::blackwell::Probability;
  Table table{};
  for (int i = 1; i <= 256; ++i) {
    table.fill(0, i);
    for (int power = 0; power < Table::kPowers; ++power) {
      const auto expected = 1 - std::pow(1 - i / 256., 1 << power);
      if (std::abs(table.visits<1>(0, power) - expected) > 1.e-6) return false;
    }
  }
  for (int slot = 0; slot < Table::kRows; ++slot) {
    table.fill(slot, slot + 1);
    if (table.visits<1>(slot, 0) != (slot + 1) / 256.f) return false;
  }
  for (int p = 0; p < Table::kPowers; ++p) {
    unsigned banks = 0;
    for (int lane = 0; lane < 32; ++lane)
      banks |= 1u << ((lane * Table::kPowers + p) % 32);
    if (banks != ~0u) return false;
  }
  return true;
}

int main(int argc, char**) {
  if (argc == 2) return probabilities() ? 0 : 3;
  if (!generations<1>() || !generations<bw::kBanks>() || !generations<bw::kSteps>()
      || !generations<bw::kSteps * bw::kBanks>() || !generations<fsla::plan::CarryLayout::kHeaders>())
    return 4;
  if (!check<32>()) return 1;
  if (!check<64>()) return 2;
  std::puts("verified both shares");
  return 0;
}
