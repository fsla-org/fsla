// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Contiguous ranges retained through the end of a carry launch.
#pragma once

#include <algorithm>
#include "common/torch_seam.cuh"

namespace fsla::carry {

struct Range {
  const char* name;
  std::uintptr_t start, end;

  static Range of(const Tensor& t, const char* name) {
    const auto p = reinterpret_cast<std::uintptr_t>(t.const_data_ptr());
    return {name, p, p + t.numel() * t.element_size()};
  }

  void disjoint(const Range& b) const {
    STD_TORCH_CHECK(end <= b.start || b.end <= start, name, " overlaps ", b.name);
  }
};

inline Range validate(const Tensor& t, int device, Dtype dtype, Shape expected, const char* name,
                      unsigned alignment = alignof(uint4)) {
  check_operand(t, dtype, device, name);
  const auto dims = t.sizes();
  STD_TORCH_CHECK(
      dims.size() == expected.size() && std::equal(dims.begin(), dims.end(), expected.begin()),
      name, " needs ", shape(expected), ", got ", shape(dims));
  const auto range = Range::of(t, name);
  STD_TORCH_CHECK(range.start % alignment == 0, name, " requires ", alignment, "-byte alignment");
  return range;
}

}  // namespace fsla::carry
