// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Launch operands for the forward carry streams.
#pragma once

#include <cmath>

#include "common/carry/fold_values.cuh"
#include "common/carry/mask_supply.cuh"

namespace fsla::carry::blackwell {

template <class Record>
struct ResidentInputs {
  const Record* records;
  unsigned box_bits;
  MaskSource masks[plan::kMaxReadTerms + 1][plan::kCarryMaxLevels];
  unsigned widths[plan::kCarryMaxLevels];
  unsigned terms, tokens, cluster;
  bool deposit_masked;
  const unsigned char* entry;
  unsigned char* exit;
  unsigned storage_shift;
  unsigned leaf_bits;
  FoldInputs writers;
  DigitMaps readers;

  __host__ __device__ constexpr unsigned words() const {
    return (tokens + InstructionBatch::kActions - 1) / InstructionBatch::kActions;
  }
};

struct MaskLimit {
  unsigned tokens;

  __host__ __device__ constexpr unsigned valid_bits(unsigned word) const {
    const unsigned full = tokens / InstructionBatch::kActions;
    const unsigned tail = tokens % InstructionBatch::kActions;
    return word < full ? ~0u : word == full ? (1u << tail) - 1 : 0u;
  }
};

struct ScheduleInputs : ResidentInputs<plan::CarryPlan> {
  const float* reader_products;
  float *numerator, *denominator;
  float byte_unit;

  //: Read factors contain only unscaled digits. Move the raw BF16 byte exponent
  //: into the unit once. Every nonzero product remains normal at depths 1..4.
  static float read_unit(int levels) {
    const auto unit = static_cast<float>(std::pow(255.0, -levels));
    return std::ldexp(unit, 127 + ops::kByteScaleBits);
  }
};

}  // namespace fsla::carry::blackwell
