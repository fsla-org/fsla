// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Check the paired planner's physical intervals without launching a numerical carry.
#include <algorithm>
#include <cstdio>

#include "plan/carry_plan.h"

namespace {
using fsla::plan::CarryPair;
using fsla::plan::CarryPlan;

template <int Depth, int Share>
bool valid(const CarryPlan& plan, unsigned volume, unsigned fold, unsigned read) {
  constexpr unsigned capacity = CarryPair::kRequiredBytes;
  const auto r = fsla::plan::carry_route<Depth, Share>(plan, capacity);
  const unsigned n = std::min(fold, Share == 64 ? 64u : 128u);
  const unsigned slots = Share == 64 || n == 128 ? 4 : 8;
  if (!r.end || r.end > capacity || r.volume() != volume || r.fold() != fold
      || r.fragment() != n || r.read() != read || r.band() > read || r.group() * 16 > r.band()
      || r.fold_depth() < 2 || r.read_depth() < 2)
    return false;
  if (r.a != 56 * 1024 + volume * (2 * Share + 24) || r.b != r.a + 4096 * r.group()
      || r.fold_raw != r.b + slots * n * 32 || !r.fold_pitch || !r.read_pitch)
    return false;
  return r.read_raw == r.fold_raw + r.fold_pitch * r.fold_depth()
         && r.end == r.read_raw + r.read_pitch * r.read_depth();
}

template <int Depth, int Share>
bool shapes(CarryPlan& plan, int axis = 0, unsigned volume = 1) {
  if (axis == Depth) {
    //: Traverse the same box in opposite orders. Both leading levels must span a line.
    if (plan.box[0] < 16 || plan.box[Depth - 1] < 16) return true;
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
        if (!valid<Depth, Share>(plan, volume, f, r)) {
          std::fprintf(stderr, "depth=%d share=%d volume=%u fold=%u read=%u\n", Depth, Share,
                       volume, f, r);
          return false;
        }
      }
    }
    return true;
  }
  for (unsigned w = 1; w <= 256 && w * volume <= CarryPair{Share}.leaves(); w *= 2) {
    plan.box[axis] = w;
    if (!shapes<Depth, Share>(plan, axis + 1, volume * w)) return false;
  }
  return true;
}

template <int Share>
bool widths() {
  CarryPlan plan{};
  return shapes<1, Share>(plan) && shapes<2, Share>(plan) && shapes<3, Share>(plan)
         && shapes<4, Share>(plan);
}
}  // namespace

int main() { return widths<16>() && widths<32>() && widths<64>() ? 0 : 1; }
