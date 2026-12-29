// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A producer reads its own projections. Four words per lane span the window.
#pragma once

#include <cmath>
#include <type_traits>

#include "carry/blackwell/fold_worker.cuh"
#include "carry/blackwell/packet.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"
#include "plan/carry_plan.h"

namespace fsla::carry::blackwell {

//: Two views of the planner's existing storage. The allocation sets both addresses.
//: Only the device traversal determines which one supplies a level.
struct MaskSource {
  const unsigned *original, *projected;
};

struct ScheduleInputs {
  const plan::CarryPlan* records;
  unsigned box_bits;
  MaskSource masks[plan::kMaxReadTerms + 1][plan::kCarryMaxLevels];
  unsigned widths[plan::kCarryMaxLevels];
  unsigned terms, tokens, cluster;
  const unsigned char* entry;
  unsigned char* exit;
  unsigned storage_shift;
  unsigned leaf_bits;
  FoldInputs writers;
  DigitMaps readers;
  const float* reader_products;
  float *numerator, *denominator;
  float byte_unit;

  //: Read factors contain only unscaled digits. Move the raw BF16 byte exponent
  //: into the unit once. Every nonzero product remains normal at depths 1..4.
  static float read_unit(int levels) {
    const auto unit = static_cast<float>(std::pow(255.0, -levels));
    return std::ldexp(unit, 127 + ops::kByteScaleBits);
  }

  __host__ __device__ constexpr unsigned words() const {
    return (tokens + InstructionBatch::kActions - 1) / InstructionBatch::kActions;
  }

  __host__ __device__ constexpr unsigned valid_bits(unsigned word) const {
    const unsigned full = tokens / InstructionBatch::kActions;
    const unsigned tail = tokens % InstructionBatch::kActions;
    return word < full ? ~0u : word == full ? (1u << tail) - 1 : 0u;
  }
};

//: Grid x selects the writer and box. All channel slices use the same origins.
struct MaskBox {
  unsigned writer, origin, tile_shift, extent_shift, tile_bits, column_mask, pitch_shift,
      digit_shift, product_order;

  //: Nibble i names the physical level of operand i. Order bytes once
  //: during CTA setup, leaving mask addressing in physical level order.
  __host__ __device__ unsigned axis(unsigned i) const { return (product_order >> (4 * i)) & 15; }

  __host__ __device__ unsigned ordered(unsigned word) const {
#ifdef __CUDA_ARCH__
    return ops::prmt(word, 0, product_order);
#else
    unsigned result = 0;
    for (unsigned i = 0; i < 4; ++i) {
      const auto j = axis(i);
      if (j < 4) result |= ((word >> (8 * j)) & 255) << (8 * i);
    }
    return result;
#endif
  }

  template <int Levels, bool Read, class Log>
  __host__ __device__ static MaskBox at(const ScheduleInputs& args, const plan::CarryPlan& plan,
                                        unsigned block, Log log) {
    const auto& side = Read ? plan.read : plan.fold;
    const auto* box = Read ? plan.read_box : plan.fold_box;
    unsigned outer = 0, shift = 0, extent = 0, columns = 0, pitch = 0;
    unsigned order = 0x4444u << (4 * Levels);
    static_for<Levels>([&](auto i) {
      const unsigned e = log(side.extent[i]);
      extent |= e << (8 * i);
      columns |= ((box[i] >> e) - 1) << (8 * i);
      pitch |= (log(args.widths[i]) - e + 2) << (8 * i);
    });
    unsigned rank = block & (plan.group - 1);
    unsigned number = block >> log(plan.group);
    static_for<Levels>([&](auto i) {
      const unsigned whole = plan.enclosing(i);
      const unsigned extra = log(whole) - log(box[i]);
      outer |= ((rank & ((1u << extra) - 1)) * box[i]) << (8 * i);
      rank >>= extra;
    });
    static_for<Levels>([&](auto i) {
      const unsigned f = plan.fold.order[i];
      const auto whole = plan.enclosing(f);
      const unsigned high = log(args.widths[f]) - log(whole);
      outer |= ((number & ((1u << high) - 1)) * whole) << (8 * f);
      number >>= high;
    });
    unsigned bits = 0, digit_bits = 0, digit_shift = 0;
    static_for<Levels>([&](auto i) {
      const unsigned axis = side.order[i];
      order |= axis << (4 * (Levels - 1 - i));
      shift |= bits << (8 * axis);
      digit_shift |= digit_bits << (8 * axis);
      digit_bits += log(side.extent[axis]);
      bits += log(box[axis]) - log(side.extent[axis]);
    });
    return {number, outer, shift, extent, bits, columns, pitch, digit_shift, order};
  }

  __host__ __device__ unsigned varying_bits(unsigned level, unsigned width) const {
    const unsigned at = level * 8;
    return (width - 1) & (((column_mask >> at) & 255) << ((tile_shift >> at) & 255));
  }

  //: Reuse the common intersection only when every shared axis still
  //: selects the same column. A varying axis is always loaded as a bundle.
  template <int Levels>
  __host__ __device__ unsigned common_bits(unsigned width) const {
    unsigned key = 0;
    static_for<Levels>([&](auto i) {
      const unsigned at = 8 * i;
      const unsigned bits = ((column_mask >> at) & 255) << ((tile_shift >> at) & 255);
      if (!(bits & (width - 1))) key |= bits;
    });
    return key;
  }

  __host__ __device__ unsigned column(unsigned level, unsigned tile) const {
    const unsigned at = 8 * level;
    const unsigned shift = (extent_shift >> at) & 255;
    const unsigned local = tile >> ((tile_shift >> at) & 255);
    return (((origin >> at) & 255) >> shift) | (local & ((column_mask >> at) & 255));
  }
};

//: A bundle varies in at most two tile bits. They select four adjacent words on
//: one axis or one pair on each of two axes. All other levels broadcast one word.
struct PendingMasks {
  uint4 columns[4];
  unsigned common[4];
  bool paired, present;

  __device__ MaskBatch intersect(const ScheduleInputs& args, unsigned at, unsigned width) const {
    MaskBatch out;
    static_for<4>([&](auto j) {
      uint4 x = columns[j];
      if (paired) x = {x.x & x.z, x.y & x.z, x.x & x.w, x.y & x.w};
      const unsigned common = this->common[j] & args.valid_bits(at + j);
      out.row[j] = {x.x & common, width > 1 ? x.y & common : 0, width > 2 ? x.z & common : 0,
                    width > 3 ? x.w & common : 0};
    });
    return out;
  }
};

struct MaskSupply {
  const ScheduleInputs& args;
  const MaskBox& box;
  unsigned at;

  template <int Levels>
  __device__ PendingMasks start(unsigned term, unsigned first, unsigned width,
                                const PendingMasks& prior, bool reuse) const {
    PendingMasks next;
    unsigned shared[Levels][4];
    static_for<4>([&](auto j) { next.columns[j] = {~0u, ~0u, ~0u, ~0u}; });
    unsigned wide = Levels, lo = Levels, hi = Levels;
    next.present = false;
    static_for<Levels>([&](auto l) {
      const unsigned mask = box.varying_bits(l, width);
      const auto plane = args.masks[term][l];
      const bool present = plane.original != nullptr;
      next.present |= present;
      wide = present && mask == 3 ? unsigned(l) : wide;
      lo = present && mask == 1 ? unsigned(l) : lo;
      hi = present && mask == 2 ? unsigned(l) : hi;
      static_for<4>([&](auto j) { shared[l][j] = ~0u; });
      if (ops::lane_all(present && !mask && !reuse)) {
        const auto p = address(term, l, first);
        static_for<4>([&](auto j) {
          shared[l][j] = ops::load_global_u32_if(p.word(j), at + j < args.words(), 0);
        });
      }
    });

    next.paired = lo != Levels || hi != Levels;
    if (ops::lane_all(wide != Levels)) {
      const auto p = address(term, wide, first);
      static_for<4>([&](auto j) {
        next.columns[j] = ops::load_global_vector_if(p.word(j), at + j < args.words());
      });
    }

    const auto pairs = [&](unsigned level, bool high) {
      if (ops::lane_all(level != Levels)) {
        const auto p = address(term, level, first);
        static_for<4>([&](auto j) {
          unsigned v[2];
          ops::load_global_words<2>(p.word(j), v);
          auto& x = next.columns[j];
          if (high) {
            x.z = v[0];
            x.w = v[1];
          } else {
            x.x = v[0];
            x.y = v[1];
          }
        });
      }
    };
    pairs(lo, false);
    pairs(hi, true);
    static_for<4>([&](auto j) {
      unsigned common = ~0u;
      static_for<Levels>([&](auto level) { common &= ops::taken_here(shared[level][j]); });
      next.common[j] = reuse ? prior.common[j] : common;
    });
    return next;
  }

 private:
  struct Addresses {
    std::uintptr_t base;
    unsigned stride, available;

    __device__ const unsigned* word(unsigned j) const {
      //: A two-word load past a short window uses a valid row. Clipping drops both words.
      return reinterpret_cast<const unsigned*>(base + (j < available ? j * stride : 0u));
    }
  };

  __device__ Addresses address(unsigned term, unsigned level, unsigned first) const {
    const auto& plane = args.masks[term][level];
    const unsigned shift = 8 * level;
    const auto* ptr = ((box.extent_shift >> shift) & 255) ? plane.projected : plane.original;
    const unsigned pitch = (box.pitch_shift >> shift) & 255;
    const auto words = args.words();
    const unsigned offset = at < words ? at : 0;
    //: A writer reserves its original width even when its own rows are compressed.
    const auto extent = (box.extent_shift >> shift) & 255;
    const auto base = (std::uint64_t{box.writer} * words) << (pitch + extent);
    return {reinterpret_cast<std::uintptr_t>(ptr) + base + (std::uint64_t{offset} << pitch)
                + 4 * box.column(level, first),
            1u << pitch, at < words ? words - at : 0u};
  }
};
}  // namespace fsla::carry::blackwell
