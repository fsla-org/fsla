// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Validate packed routing, gains and the disjoint byte ranges before either launch.
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>
#include "common/torch_seam.cuh"
#include "common/produce/routing.cuh"
#include "plan/environment.h"

namespace fsla::produce {
using I64 = std::int64_t;
using Layout = plan::ProduceGeometry;
inline constexpr int kTied = -1;

//: Routing planes require kRoutingAlignment. A bias view can start at any float.
inline void operand(const Tensor& tensor, int device, Dtype dtype, Shape expected, const char* name,
                    std::size_t alignment = alignof(uint4)) {
  check_operand(tensor, dtype, device, name);
  const auto dims = tensor.sizes();
  STD_TORCH_CHECK(
      dims.size() == expected.size() && std::equal(dims.begin(), dims.end(), expected.begin()),
      name, " needs ", shape(expected), ", got ", shape(dims));
  const auto address = reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr());
  STD_TORCH_CHECK(address % alignment == 0, name, " requires ", alignment, "-byte alignment");
}

//: A slice keeps the distance between sequence starts. Its map ends at the local token count.
struct HiddenLayout {
  I64 pitch;
  std::size_t span;
};

inline HiddenLayout checked_hidden(const Tensor& x, int device) {
  constexpr auto kName = "the producer's hidden states";
  constexpr I64 kElement = sizeof(std::uint16_t);
  const auto batch = x.size(0), tokens = x.size(1), hidden = x.size(2);
  STD_TORCH_CHECK(
      x.is_cuda() && x.get_device_index() == device && x.scalar_type() == Dtype::BFloat16, kName,
      " must be BF16 on the call's card");
  const auto address = reinterpret_cast<std::uintptr_t>(x.const_data_ptr());
  STD_TORCH_CHECK(address % alignof(uint4) == 0, kName, " requires 16-byte alignment");
  const auto strides = x.strides();
  STD_TORCH_CHECK(strides[2] == 1 && (tokens == 1 || strides[1] == hidden), kName,
                  " require contiguous hidden rows and tokens");
  STD_TORCH_CHECK(batch > 0 && Layout::hidden_stride_fits(tokens, hidden), kName,
                  " require a representable sequence size");
  const I64 sequence = tokens * hidden;
  const I64 step = batch == 1 ? sequence : strides[0];
  STD_TORCH_CHECK(step >= sequence && step <= Layout::kMaxMapStride / kElement
                      && step % Layout::kColumnGranule == 0,
                  kName, " require a nonoverlapping 16-byte aligned batch pitch below 2^40 bytes");
  const I64 pitch = step * kElement;
  const auto bytes = static_cast<std::size_t>(sequence * kElement);
  const auto available = std::numeric_limits<std::uintptr_t>::max() - address;
  STD_TORCH_CHECK(
      bytes <= available && static_cast<std::size_t>(batch - 1) <= (available - bytes) / pitch,
      kName, " exceed the address range");
  return {pitch, static_cast<std::size_t>(batch - 1) * pitch + bytes};
}

//: Contiguous views can start inside another operand, even across dtypes. Read-only inputs may
//: share storage. Each output must be disjoint from all inputs and every earlier output.
struct OperandRanges {
  struct Range {
    std::uintptr_t start;
    std::size_t bytes;
  };

  //: FIXED by five inputs, values, density, counts, gains, maxima and four pairs per level.
  Range ranges[5 + 5 + 4 * 2 * Layout::kMaxLevels];
  int used = 0;

  //: Include the gaps so even an output in the last sequence is checked before any write.
  void add_hidden(const Tensor& x, HiddenLayout input) {
    ranges[used++] = {reinterpret_cast<std::uintptr_t>(x.const_data_ptr()), input.span};
  }

  void add(const Tensor& tensor, bool writable, std::size_t alignment = 1) {
    const auto elements = tensor.numel();
    if (elements == 0) return;
    const auto address = reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr());
    const auto prefix = address % alignment;
    const Range next{address - prefix,
                     static_cast<std::size_t>(elements) * tensor.element_size() + prefix};
    if (writable) {
      for (int i = 0; i < used; ++i) {
        const auto& other = ranges[i];
        const bool apart = next.start < other.start ? other.start - next.start >= next.bytes
                                                    : next.start - other.start >= other.bytes;
        STD_TORCH_CHECK(apart, "producer writable storage overlaps another operand");
      }
    }
    ranges[used++] = next;
  }
};

//: A level's aligned width: the next power of two at or above 16.
inline int aligned(I64 width) {
  int out = Layout::kBlockDigits;
  while (out < width) out *= 2;
  return out;
}

struct Routing {
  plan::ProduceCall call;
  int row_widths[Layout::kMaxRows]{};
  RowTarget target[Layout::kMaxRows]{};
  std::int8_t gain_slot[1 + Layout::kMaxTerms]{};
  int rows = 0, gain_count = 0;
  I64 routing = 0;
  HiddenLayout input;

  //: One extra maximum per distinct level-zero solve lacking an ungained scale on every use.
  int maximum_slots(std::int8_t* slots) const {
    const auto tied = target[0].tied;
    bool save_write = gain_slot[0] >= 0;
    for (int g = 0; g < call.read_terms; ++g)
      if ((tied & (1u << g)) && gain_slot[g + 1] < 0) save_write = false;
    int count = 0;
    slots[0] = save_write ? static_cast<std::int8_t>(count++) : -1;
    for (int g = 0; g < call.read_terms; ++g) {
      const bool save = !(tied & (1u << g)) && gain_slot[g + 1] >= 0;
      slots[g + 1] = save ? static_cast<std::int8_t>(count++) : -1;
    }
    return count;
  }
};

inline Routing routing_geometry(const std::vector<I64>& widths, const std::vector<I64>& codes,
                                const std::vector<I64>& gain_slots, I64 terms, I64 heads,
                                I64 hidden, I64 channels, I64 batch_terms) {
  const I64 levels = static_cast<I64>(widths.size());
  STD_TORCH_CHECK(levels >= 1 && levels <= Layout::kMaxLevels && codes.size() % levels == 0,
                  "the producer takes one to four levels and a solve code a side and level");
  for (const I64 width : widths)
    STD_TORCH_CHECK(width >= 1 && width <= Layout::kTileColumns,
                    "the producer's level width is 1 to 256, got ", width);
  const I64 sides = static_cast<I64>(codes.size()) / levels;
  STD_TORCH_CHECK(sides == terms + 1 && terms >= 1 && terms <= Layout::kMaxTerms
                      && static_cast<I64>(gain_slots.size()) == sides,
                  "the producer takes 1 to 16 read terms and a gain slot a side");
  Routing result{};
  auto& [call, row_widths, target, gain_slot, rows, gain_count, routing, input] = result;
  call = {widths, terms, heads, hidden, channels, batch_terms, {false, false, false}, false};
  for (I64 side = 0; side < sides; ++side) {
    for (I64 level = 0; level < levels; ++level) {
      const I64 code = codes[side * levels + level];
      const I64 solve = code == kTied ? codes[level] : code;
      STD_TORCH_CHECK(
          solve >= kSoftmax && solve <= kSparsemax && (code != kTied || side != 0),
          "the producer solves softmax and entmax at 1.5 and 2; a read level may be tied");
      const bool masked = solve != kSoftmax;
      if (code == kTied) {
        call.tied = true;
        target[level].tied |= 1u << (side - 1);
        continue;
      }
      call.solves[solve] = true;
      target[rows] = {0, static_cast<std::uint8_t>(level), static_cast<std::uint8_t>(side),
                      static_cast<std::uint8_t>(solve), masked};
      row_widths[rows++] = static_cast<int>(widths[level]);
      routing += widths[level];
    }
    const I64 slot = gain_slots[side];
    STD_TORCH_CHECK(slot == -1 || slot == gain_count,
                    "the gain columns follow the routing columns in write then read-term order");
    gain_slot[side] = static_cast<std::int8_t>(slot);
    gain_count += slot >= 0;
  }
  return result;
}

inline Routing checked_routing(const Tensor& x, const Tensor& route_W,
                               const std::optional<Tensor>& route_bias, const Tensor& gain_bias,
                               const Tensor& v_W, const std::vector<I64>& widths,
                               const std::vector<I64>& codes, const std::vector<I64>& gain_slots,
                               int device) {
  STD_TORCH_CHECK(x.dim() == 3 && route_W.dim() == 3 && v_W.dim() == 2,
                  "the producer takes x [B, T, hidden], route_W [H, columns, hidden] and v_W "
                  "[H d_v, hidden]");
  const I64 batch = x.size(0), hidden = x.size(2), heads = route_W.size(0);
  STD_TORCH_CHECK(heads >= 1 && v_W.size(0) % heads == 0, "v_W holds a whole d_v a write head");
  const I64 channels = v_W.size(0) / heads;
  STD_TORCH_CHECK(channels % 2 == 0 && channels >= 2 && channels <= Layout::kTileColumns,
                  "the producer's value channels are even and at most 256, got ", channels);
  STD_TORCH_CHECK(Layout::valid_hidden(hidden),
                  "the producer's hidden width is a multiple of 8, at least 8, got ", hidden);

  const I64 levels = static_cast<I64>(widths.size());
  STD_TORCH_CHECK(levels >= 1 && levels <= Layout::kMaxLevels,
                  "the producer takes one to four levels");
  const I64 terms = static_cast<I64>(codes.size()) / levels - 1;
  STD_TORCH_CHECK(terms >= 1 && batch > 0 && heads <= INT64_MAX / terms / batch,
                  "the producer needs a representable read term count");
  auto result = routing_geometry(widths, codes, gain_slots, terms, heads, hidden, channels,
                                 batch * heads * terms);
  const auto routing = result.routing, gain_count = static_cast<I64>(result.gain_count);
  result.input = checked_hidden(x, device);
  operand(route_W, device, Dtype::BFloat16, {heads, routing + gain_count, hidden},
          "the producer's routing weights");
  operand(v_W, device, Dtype::BFloat16, {heads * channels, hidden}, "the producer's value weights");
  operand(gain_bias, device, Dtype::Float, {heads, gain_count}, "the producer's gain bias",
          alignof(float));
  if (route_bias)
    operand(*route_bias, device, Dtype::Float, {heads, routing}, "the producer's routing bias",
            alignof(float));
  return result;
}
}  // namespace fsla::produce
