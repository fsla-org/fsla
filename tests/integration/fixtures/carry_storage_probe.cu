// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Exercise the Blackwell placement functions on the host, with a distinct label per physical element.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>

#include "carry/blackwell/address.cuh"
#include "carry/blackwell/expand.cuh"
#include "carry/blackwell/issue.cuh"
#include "carry/blackwell/list.cuh"
#include "carry/blackwell/queue.cuh"
#include "carry/blackwell/storage.cuh"

namespace bw = fsla::carry::blackwell;
using Build = fsla::arch::BuildTag<fsla::arch::Build{fsla::arch::kBuiltCc[0]}>;

namespace {

struct Shape {
  struct {
    int levels;
  } arm;
  int widths[4], order[4], rows, parts;
  int volume() const { return rows; }
  int slices() const { return parts; }
};

template <int Depth, int Share>
bool placement(Shape shape, fsla::plan::CarryPlan plan) {
  using S = bw::Storage<Build, Depth, Share>;
  using Box = bw::Box<Depth>;
  unsigned long long leaves = 1;
  for (int i = 0; i < Depth; ++i) leaves *= shape.widths[i];
  const unsigned boxes = leaves / shape.rows;
  do {
    const auto grid = bw::Grid::from(shape);
    do {
      do {
        if (plan.box[plan.fold.order[0]] < 16 || plan.box[plan.read.order[0]] < 16) continue;
        for (unsigned id : {0u, boxes / 2, boxes - 1, boxes, 2 * boxes - 1}) {
          for (int slice = 0; slice < shape.parts; ++slice) {
            const auto box = Box::at(grid, plan, id * shape.parts + slice);
            if (box.head != id / boxes || box.slice != static_cast<unsigned>(slice)) return false;
            unsigned banks = 0;
            for (int row = 0; row < shape.rows; ++row) {
              int inner[4]{}, outer[4]{};
              unsigned n = id % boxes;
              int r = row;
              for (int j = 0; j < Depth; ++j) {
                int i = plan.fold.order[j];
                inner[i] = r % plan.box[i];
                r /= plan.box[i];
                const int radix = shape.widths[i] / plan.box[i];
                outer[i] = (n % radix) * plan.box[i];
                n /= radix;
              }
              unsigned long long leaf = id / boxes;
              int image = 0;
              for (int j = Depth - 1; j >= 0; --j) {
                int i = shape.order[j];
                leaf = leaf * shape.widths[i] + outer[i] + inner[i];
                i = plan.read.order[j];
                image = image * plan.box[i] + inner[i];
              }
              if (box.in_head(grid, row) != leaf % leaves || box.image_row(row) != static_cast<unsigned>(image))
                return false;
              if (box.local(row, box.fold) != box.local(image, box.read)) return false;
              int line = S::image(image, 0, row & box.skew_mask);
              if (line < 0 || line + Share >= S::kLayout.image_bytes() / 16) return false;
              banks |= 1u << (line % 8);
              if (row % 8 == 7) {
                if (banks != 255) return false;
                banks = 0;
              }
            }
          }
        }
      } while (std::next_permutation(plan.read.order, plan.read.order + Depth));
    } while (std::next_permutation(plan.fold.order, plan.fold.order + Depth));
  } while (std::next_permutation(shape.order, shape.order + Depth));
  return true;
}

template <int Depth, int Share>
bool addressing(Shape shape, int first, int second) {
  fsla::plan::CarryPlan plan{};
  for (int i = 0; i < Depth; ++i) {
    plan.box[i] = i == first ? 16 : i == second ? shape.rows / 16 : 1;
    plan.fold.order[i] = plan.read.order[i] = i;
  }
  return placement<Depth, Share>(shape, plan);
}

bool fragments() {
  fsla::plan::CarryTraversal side{};
  for (int i = 0; i < 4; ++i) side.order[i] = i;
  do {
    for (unsigned batch : {16u, 32u, 64u, 128u, 256u}) {
      const unsigned sizes[] = {batch, 512 / batch, 2, 1};
      bw::Box<4> box{};
      unsigned shift = 0;
      for (int j = 0; j < 4; ++j) {
        const int i = side.order[j];
        box.fold |= shift << (i * 8);
        box.mask |= (sizes[j] - 1) << (i * 8);
        box.origin |= (256 - sizes[j]) << (i * 8);
        shift += bw::bits(sizes[j]);
      }
      for (unsigned span = 16; span <= 1024; span *= 2) {
        unsigned left = span;
        for (int j = 0; j < 4; ++j) {
          const auto n = std::min(left, sizes[j]);
          side.extent[side.order[j]] = n;
          left /= n;
        }
        const auto map = bw::Fragment<4>::make(box, side, box.fold);
        if (map.span != span) return false;
        for (unsigned row = 0; row < 1024; row += 16) {
          unsigned r = row;
          for (int j = 0; j < 4; ++j) {
            const int i = side.order[j];
            unsigned before = 0;
            for (int k = 0; k < i; ++k) before += (side.extent[k] + 15) / 16;
            const unsigned d = 256 - sizes[j] + r % sizes[j];
            const auto line = before + d % side.extent[i] / 16;
            const auto expected = line * 256 + d % 16;
            if (map.axis[j].offset(row) != expected) return false;
            if (j == 0 && map.axis[0].base + (row & map.axis[0].mask) * 16 != expected)
              return false;
            r /= sizes[j];
          }
        }
      }
    }
  } while (std::next_permutation(side.order, side.order + 4));
  return true;
}

//: Compare every wrapped descriptor with separately constructed fields, including the upper word.
template <int Share>
bool operand_descriptors() {
  using I = bw::Issue<Build, 2, Share>;
  using B = fsla::ops::MatrixDescriptor;
  constexpr unsigned step = Share * 2;
  for (unsigned size = 1; size <= 64; ++size)
    for (unsigned before = 0; before <= 64; ++before) {
      const auto start = before * step;
      const auto ones = (before + size) * step;
      if (ones >= 16384) continue;
      const auto base = B::mn<Share * 2>(start, ones - start, Share);
      for (unsigned unit = 0; unit < size * 2; ++unit) {
        const auto line = start + (unit % size) * step;
        const auto expected = B::mn<Share * 2>(line, ones - line, Share);
        if (I::value(base, unit, size).value != expected.value) return false;
      }
    }
  I issue{};
  issue.image = 320;
  for (unsigned shift = 0; shift <= 10; ++shift)
    for (unsigned mask : {0u, 7u}) {
      issue.skew_mask = mask;
      issue.skew_shift = shift;
      for (unsigned row = 0; row < 32768 / Share; row += 32) {
        const auto a = issue.published(row);
        if (issue.next_image(a).value != issue.published(row + 16).value) return false;
      }
    }
  return true;
}

bool tensor_steps() {
  if (!operand_descriptors<32>() || !operand_descriptors<64>()) return false;
  for (unsigned first = 0; first < 4; ++first)
    for (unsigned units = 1; units <= 4 - first; ++units) {
      const auto mask = bw::StripeMask::disabled(first, units);
      for (unsigned rank = 0; rank < 4; ++rank) {
        const bool off = rank < first || rank >= first + units;
        if (bw::digit(mask, rank) != (off ? 255u : 0u)) return false;
      }
    }
  for (unsigned span = 16; span <= 1024; span *= 2) {
    for (unsigned row = 0; row < 1024; row += span) {
      const auto d = bw::StripeMask::fold(row, span);
      const unsigned m = span >= 128 ? 128 : 64;
      for (unsigned r = 0; r < m; ++r) {
        const unsigned first = row / m * m;
        const auto lane = bw::Tensor<64>::lane((first + r) % 128);
        const bool disabled = first + r < row || first + r >= row + span;
        if (bw::digit(d, lane / 32) != (disabled ? 255u : 0u)) return false;
      }
    }
  }
  using B = fsla::ops::MatrixDescriptor;
  constexpr auto read = B::mn<0>(123, 73, 8).value;
  constexpr auto fold = B::mn<128>(6400, 512, 64).value;
  return (read >> 32) == 0x4008 && (read & 0xffffffffu) == 0x49007b
         && (fold >> 32) == 0x40004040 && (fold & 0xffffffffu) == 0x2001900;
}

bool fold_turns() {
  bw::FoldStage stage{};
  unsigned n = 0;
  for (unsigned span = 16; span <= 1024; span *= 2) {
    const unsigned slabs = std::max(1u, span / 128);
    for (unsigned count = 0; count <= 64; ++count) {
      bw::FoldBurst job{};
      job.steps = (count + 15) / 16;
      unsigned k = 0, block = 0;
      for (;;) {
        if (stage.index() != static_cast<int>(n % bw::kFoldStages)
            || stage.phase() != n / bw::kFoldStages % 2 || stage.first() != (n < bw::kFoldStages))
          return false;
        if (job.k != k || job.block != block) return false;
        stage.advance();
        ++n;
        if (!count) break;
        k += std::min(2u, job.steps - k);
        if (k == job.steps) {
          k = 0;
          ++block;
        }
        if (job.advance(slabs) != (block == slabs)) return false;
        if (block == slabs) break;
      }
      if (job.k || job.block) return false;
    }
  }
  return true;
}

//: Each bit of a command's enable mask must reach the same logical slot as the rank's decode.
template <bool Read>
bool frames(unsigned span, unsigned capacity, unsigned cursor, unsigned code) {
  bw::Frame<Read> frame[4]{};
  unsigned expected[4]{}, counts[4]{}, used = 0, length = 0, max_steps = 0;
  for (unsigned j = 0; j < 4; ++j, code /= 5) {
    const unsigned width = code % 5;
    if (!width) continue;
    const unsigned row = Read ? (63 - j * 13) * 16 : 1024 - std::max(64u, span) + j * span;
    if (row >= 1024) break;
    const unsigned count = 16 * width - (j + cursor) % 16;
    const bool fits = Read ? used + width <= 4 : row < 1024 && used + width <= capacity / 2;
    if (frame[0].accepts(row, width, capacity) != fits) return false;
    if (!fits) break;
    for (unsigned rank = 0; rank < 4; ++rank)
      frame[rank].append(row, span, (cursor + used) % capacity, count, capacity, rank);
    if (!Read && frame[0].accepts(row, width, capacity)) return false;
    expected[length] = row;
    counts[length++] = count;
    used += width;
    max_steps = std::max(max_steps, width);
  }

  for (bool last : {false, true}) {
    if (!used && !last) continue;
    const auto extent = bw::FrameExtent{max_steps, last}.pack();
    fsla::plan::CarrySlot slot{};
    slot.origin = cursor | extent;
    slot.units = used;
    slot.commands = frame[0].commands;
    bw::FoldBurst fold{};
    bw::ReadBurst read{};
    fold.open(slot);
    read.open(slot);
    if (fold.last != last || read.last != last || fold.first != cursor || fold.steps != max_steps)
      return false;
    for (unsigned rank = 0; rank < 4; ++rank) {
      const auto word = frame[rank].stripe | extent;
      const auto decoded = bw::FrameExtent::unpack(word);
      if (decoded.last != last || decoded.steps != max_steps) return false;
      if (bw::Stripe::unpack(word).pack() != frame[rank].stripe) return false;
    }
  }

  unsigned offset = 0, row_mask = 0;
  if (frame[0].steps != max_steps || frame[0].units != used || frame[0].length != length)
    return false;
  auto commands = frame[0].commands;
  for (unsigned i = 0; i < length; ++i, commands >>= 8) {
    const auto cmd = bw::Command::next(commands);
    if (cmd.row != expected[i] || cmd.units != (counts[i] + 15) / 16) return false;
    const auto first = Read ? offset * 16 : cmd.row % 64;
    const auto rows = Read ? cmd.units * 16 : span;
    const auto bits = Read ? bw::StripeMask::disabled(offset, cmd.units) : bw::StripeMask::fold(cmd.row, span);
    for (unsigned rank = 0; rank < 4; ++rank) {
      const bool off = rank * 16 < first || rank * 16 >= first + rows;
      if (bw::digit(bits, rank) != (off ? 255u : 0u)) return false;
      if (off) continue;
      if (row_mask & (1u << rank)) return false;
      row_mask |= 1u << rank;
      const auto stripe = bw::Stripe::unpack(frame[rank].stripe);
      const unsigned count = Read ? std::min(16u, counts[i] - (rank - offset) * 16) : counts[i];
      const unsigned unit = (cursor + (Read ? rank : offset)) % capacity;
      if (stripe.row != cmd.row || stripe.count != count || stripe.start != unit) return false;
    }
    offset += cmd.units;
  }
  for (unsigned rank = 0; rank < 4; ++rank)
    if (!(row_mask & (1u << rank)) && frame[rank].stripe) return false;
  return offset == used;
}

//: Replay votes with a carried prefix. Every eligible rank belongs to one bank and one lane.
bool compaction() {
  for (int size : {16, 32, 64})
    for (int prefix = 0; prefix < size; ++prefix)
      for (int active = 0; active <= 32; ++active) {
        int count = prefix;
        int pending = active;
        int seen = 0;
        do {
          unsigned banks = 0;
          int end = count;
          for (int lane = 0; lane < 32; ++lane) {
            const bool present = (lane * 13) % 32 < pending;
            int below = 0;
            for (int i = 0; i < lane; ++i) below += (i * 13) % 32 < pending;
            const auto r = bw::Round::place(count, size, below, pending, present);
            if (r.count != std::min(size, count + pending)) return false;
            if (!r.take) continue;
            const unsigned bank = 1u << (r.rank % 32);
            if (!present || r.rank != end++ || (bank & banks)) return false;
            banks |= bank;
            ++seen;
          }
          if (end != std::min(size, count + pending)) return false;
          pending -= end - count;
          count = end == size ? 0 : end;
        } while (pending);
        if (seen != active || count != (prefix + active) % size) return false;
      }
  return true;
}

bool packed_slots() {
  for (unsigned size : {8u, 13u, 23u, 32u, 64u})
    for (unsigned start = 0; start < size; ++start)
      for (unsigned pattern = 0; pattern < 625; ++pattern) {
        if (!frames<true>(16, size, start, pattern)) return false;
        for (unsigned span = 16; span <= 1024; span *= 2)
          if (!frames<false>(span, size, start, pattern)) return false;
      }
  for (unsigned span = 16; span <= 1024; span *= 2)
    for (unsigned row = 0; row < 1024; row += span)
      for (unsigned size = 1; size <= 4; ++size) {
        const auto value = bw::Command::next(bw::Command{row, size}.pack());
        if (value.row != row || value.units != size) return false;
      }
  return true;
}

bool ticket_runs() {
  for (int tiles = 1; tiles <= 64; tiles *= 2)
    for (int writers = 1; writers <= std::min(tiles, 2); ++writers)
      for (int run = 1; run <= std::min(tiles / writers, 4); run *= 2) {
        unsigned seen[64]{};
        for (int stream = 0; stream < writers; ++stream) {
          bw::Ticket t{0, stream * run, 0};
          for (int i = 0; i < tiles / writers; ++i) {
            if (t.tile < 0 || t.tile >= tiles || t.tile / run % writers != stream) return false;
            ++seen[t.tile];
            const bool end = t.advance(1, writers, tiles, stream * run, run);
            if (end != (i + 1 == tiles / writers)) return false;
          }
          if (t.window != 1 || t.tile != stream * run) return false;
        }
        if (std::count(seen, seen + tiles, 1u) != tiles) return false;
      }
  return true;
}

bool bank_turns() {
  bw::ReadStages stages{};
  bw::Bank bank{};
  unsigned used[2]{};
  bw::ReadBurst job{};
  for (unsigned i = 0; i < 4096; ++i) {
    const int b = bank.index();
    auto stage = stages.at(b);
    const unsigned runs = i % 11 == 0 ? 0 : 1u << ((i * 3) % 7);
    const bool last = !runs || i % 3 == 0;
    fsla::plan::CarrySlot slot{};
    slot.units = runs ? 1 : 0;
    slot.origin = bw::FrameExtent{slot.units, last}.pack();
    job.open(slot);
    unsigned issued = 0;
    do {
      if (job.k != issued || job.last != last) return false;
      const unsigned n = used[b]++;
      if (stage.index() != static_cast<int>(n % bw::kReadStages)
          || stage.phase() != (n / bw::kReadStages) % 2 || stage.first() != (n < bw::kReadStages))
        return false;
      if (runs) issued += runs == 1 ? 1 : bw::kBurst;
      stage.advance();
      if (job.advance(runs ? runs : 64) != (issued == runs)) return false;
    } while (issued < runs);
    if (issued != runs || job.k) return false;
    stages.save(b, stage);
    bank.advance();
  }
  return true;
}

//: Write compact indices, load a vector per row group, and decode the tensor descriptor independently.
template <int Share>
bool value_lines() {
  using V = bw::ValueLayout<Share>;
  constexpr unsigned lines = Share / 8;
  constexpr unsigned per_unit = 16 * lines;
  constexpr unsigned capacity = 23;
  for (unsigned start : {0u, capacity - 1}) {
    for (unsigned count = 1; count <= 64; ++count) {
      unsigned ids[capacity * 16]{};
      const unsigned units = (count + 15) / 16;
      for (unsigned t = 0; t < units * 16; ++t) {
        const unsigned unit = (start + t / 16) % capacity;
        const unsigned pos = V::index(t % 16);
        if (pos >= 16 || ids[unit * 16 + pos]) return false;
        ids[unit * 16 + pos] = t < count ? 17 + t * 3 : ~0u;
      }
      for (unsigned channels = 8; channels <= 3 * Share; channels += 8) {
        for (unsigned slice = 0; slice * Share < channels; ++slice) {
          for (unsigned u = 0; u < units; ++u) {
            const auto unit = (start + u) % capacity;
            unsigned seen[per_unit]{};
            for (unsigned lane = 0; lane < 32; ++lane) {
              const unsigned first = V::first(lane);
              if (first % V::kCopies || first + V::kCopies > 16) return false;
              const unsigned column = V::column(slice, lane);
              const auto limit = V::limit(column, channels);
              if ((0x7ffffffeu < limit) != (column < channels)) return false;
              for (unsigned i = 0; i < V::kCopies; ++i) {
                const unsigned pos = V::line(lane, i);
                if (pos >= per_unit || ++seen[pos] != 1) return false;
                const unsigned row = pos / lines;
                const unsigned octet = (pos % lines) ^ ((row * Share * 2 / 128) % lines);
                if (column != slice * Share + octet * 8) return false;
                const unsigned t = u * 16 + row;
                const auto id = ids[unit * 16 + first + i];
                if (id != (t < count ? 17 + t * 3 : ~0u)) return false;
                if ((id < limit) != (t < count && column + 8 <= channels)) return false;
              }
            }
            for (unsigned hits : seen)
              if (hits != 1) return false;
          }
        }
      }
    }
  }
  return true;
}

bool value_rows() {
  for (unsigned heads : {1u, 2u, 3u, 7u, 16u, 39u, 64u, 257u, 65535u}) {
    const bw::BatchStride stride{heads, ~0u / heads};
    for (unsigned head : {0u, heads - 1, heads, 2 * heads + 1, 536870910u}) {
      for (unsigned tokens : {1u, 23u, 1025u, 65536u}) {
        const auto row = static_cast<unsigned long long>(head / heads) * tokens * heads + head % heads;
        if (row <= 0x7fffffffu && stride.first(head, tokens) != row) return false;
      }
    }
  }
  return true;
}

bool queue_reuse() {
  for (int size = 4; size <= 64; ++size) {
    bw::Queue q{{}, {}, 0, 0, size};
    std::vector<int> headers(16, -1), payload(size, -1);
    int oldest = 0, cursor = 0;
    for (int i = 0; i < 4096; ++i) {
      const int count = i % 23 < 17 && i % 127 < 20 ? 0 : (i * 17 + i / 19) % 65;
      while (!q.fits(bw::Queue::units(count))) {
        if (oldest >= i || q.oldest.index() != oldest % 16) return false;
        const int previous = headers[oldest % 16];
        if (previous < 0) return false;
        headers[oldest % 16] = -1;
        for (int pos = 0; pos < previous; pos += 16) {
          if (payload[cursor] != oldest) return false;
          payload[cursor] = -1;
          cursor = (cursor + 1) % size;
        }
        q.retire(bw::Queue::units(previous));
        ++oldest;
      }
      if (headers[i % 16] != -1 || q.producer.index() != i % 16) return false;
      headers[i % 16] = count;
      for (int pos = 0; pos < count; pos += 16) {
        auto& owner = payload[(q.cursor + pos / 16) % size];
        if (owner != -1) return false;
        owner = i;
      }
      q.post(bw::Queue::units(count), size);
      if (q.outstanding != i + 1 - oldest || q.free != std::count(payload.begin(), payload.end(), -1))
        return false;
    }
  }
  return true;
}

bool writer_turns() {
  bw::Writers streams{};
  int posted[2]{};
  for (int a = 0; a < 100; ++a) {
    for (int b = 0; b < 100; ++b) {
      streams.begin(2);
      int left[2]{std::max(a, 1), std::max(b, 1)};
      const int headers = left[0] + left[1];
      for (int i = 0; i < headers; ++i) {
        int stream = streams.stream;
        if (!streams.pending || left[stream] <= 0 || streams.turn().index() != (posted[stream] % 16))
          return false;
        ++posted[stream];
        streams.advance(--left[stream] == 0);
      }
      if (streams.pending || left[0] || left[1]) return false;
    }
  }
  for (int heads : {1, 2, 3, 4, 8})
    for (int stride : {1, 2})
      for (int first = 0; first < stride; ++first) {
        bw::Ticket key{0, first, 0};
        for (int window = 0; window < 17; ++window)
          for (int tile = first; tile < 32; tile += stride)
            for (int head = 0; head < heads; ++head) {
              if (key.window != window || key.tile != tile || key.head != head) return false;
              const bool end = key.advance(heads, stride, 32, first);
              if (end != (tile + stride >= 32 && head + 1 == heads)) return false;
            }
      }
  return true;
}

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
    if (T::lane(T::row(lane / 32, lane % 32)) != lane) return false;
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

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--orders") {
    if (!compaction() || !packed_slots() || !ticket_runs() || !fragments() || !fold_turns() || !bank_turns() || !tensor_steps()) return 8;
    return addressing<1, 32>({{1}, {16}, {0}, 16, 1}, 0, -1)
                   && addressing<2, 64>({{2}, {256, 256}, {0, 1}, 512, 2}, 0, 1)
                   && addressing<3, 32>({{3}, {16, 64, 128}, {0, 1, 2}, 1024, 1}, 0, 1)
                   && addressing<4, 64>({{4}, {256, 256, 256, 256}, {0, 1, 2, 3}, 512, 2}, 0, 1)
               ? 0 : 5;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--queues")
    return value_rows() && queue_reuse() && writer_turns() ? 0 : 7;
  if (argc != 1) return 6;
  if (!generations<1>() || !generations<bw::kBanks>() || !generations<bw::kSteps>()
      || !generations<bw::kSteps * bw::kBanks>() || !generations<fsla::plan::CarryLayout::kHeaders>())
    return 4;
  if (!value_lines<32>() || !value_lines<64>()) return 9;
  if (!check<32>()) return 1;
  if (!check<64>()) return 2;
  std::puts("verified both shares");
  return 0;
}
