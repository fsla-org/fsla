// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Check the planner's probability table and bank layout on the host.
#include <cmath>

#include "carry_plan/blackwell/geometry.cuh"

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

int main() { return probabilities() ? 0 : 1; }
