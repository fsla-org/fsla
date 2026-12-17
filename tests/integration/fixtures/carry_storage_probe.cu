// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Exercise the Blackwell placement functions on the host, with a distinct label per physical element.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>

#include "carry/blackwell/address.cuh"
#include "carry/blackwell/drain.cuh"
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
              if (box.in_head(grid, row) != leaf % leaves
                  || box.image_row(row) != static_cast<unsigned>(image))
                return false;
              if (box.local(row, box.fold) != box.local(image, box.read)) return false;
              int line = S::image(S::permute(image), 0, row & box.skew_mask);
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

bool mask_groups(const bw::Box<4>& box, const fsla::plan::CarryTraversal& side, unsigned span) {
  using L = bw::Listing<4, 1024, false>;
  fsla::plan::CarryPlan plan{};
  plan.fold = side;
  bw::Arguments args{};
  args.tokens = 1088;
  args.record = &plan;
  args.grid.volume = 10;
  unsigned present = 0;
  for (int i = 0; i < 4; ++i) {
    if (i == 1) continue;
    args.write.masks[i] = args.write.ranges[i] = &present;
  }
  const unsigned tiles = 1024 / span;
  for (unsigned lists : {1u, 2u, 4u}) {
    if (lists > tiles) continue;
    for (unsigned tile = 0; tile < tiles; tile += lists) {
      const auto list = L::open(args, box, tile % 32);
      for (unsigned member = 0; member < 2; ++member) {
        L::Schedule<2> schedule;
        schedule.prepare(list, lists, member);
        const auto start = tile < 32 ? list.low : list.high;
        for (unsigned j = 0; j < 2; ++j) {
          const auto rank = member + 2 * j;
          const auto at = box.origin | box.local((tile + rank) * span, box.fold);
          if (rank < lists && (start | schedule.offset[j]) != at) return false;
          for (int i = 0; i < 4; ++i) {
            const auto words = i != 1 && rank < lists ? 34u : 0u;
            if (schedule.limit[i][j] != words) return false;
            const auto width = side.extent[i];
            if (rank < lists
                && bw::digit(start, i) / width + schedule.column[i][j] != bw::digit(at, i) / width)
              return false;
          }
        }
      }
    }
  }
  return true;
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
        if (!mask_groups(box, side, span)) return false;
        for (unsigned row = 0; row < 1024; row += 16) {
          unsigned r = row;
          for (int j = 0; j < 4; ++j) {
            const auto i = side.order[j];
            const bw::Axis axis{nullptr, 0, static_cast<unsigned>(i), bw::digit(box.fold,i), bw::digit(box.mask,i)};
            const unsigned d = 256 - sizes[j] + r % sizes[j];
            if ((bw::digit(box.origin,i) | axis.coordinate(row)) != d) return false;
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
        if (I::value(base, unit % size).value != expected.value) return false;
      }
    }
  return true;
}

bool handoff_counts() {
  bw::Handoffs edges{};
  fsla::plan::CarrySlot slots[4]{};
  bool unique = true;
  for (int thread = 0; thread < 512; ++thread) {
    bw::for_each_handoff(edges, slots, thread, [&](bw::Signal& signal, int arrivals) {
      if (signal) unique = false;
      signal = arrivals;
    });
  }
  if (!unique || edges.image.ready != 4 || edges.image.released != 7 + 1) return false;
  for (const auto& stage : edges.fold)
    if (stage.ready != 4 || stage.released != 1) return false;
  for (const auto& slot : slots)
    if (slot.header_ready != 2 || slot.values_ready != 64 || slot.released != 1) return false;
  return true;
}

bool tensor_steps() {
  for (unsigned i = 0; i < 4096; ++i) {
    const unsigned sequence = i - 2048u;
    const bw::Header head{sequence};
    const bw::FoldStage operand{sequence};
    if (head.index() != static_cast<int>(i % 2) || head.phase() != (i / 2) % 2) return false;
    if (bw::Tensor<64>::operand(operand.index() * bw::kBurst) != static_cast<int>((i % 4) * 16)
        || operand.phase() != (i / 4) % 2)
      return false;
  }
  if (!operand_descriptors<32>() || !operand_descriptors<64>()) return false;
  for (unsigned first = 0; first < 4; ++first)
    for (unsigned units = 1; units <= 4 - first; ++units) {
      for (unsigned rank = 0; rank < 4; ++rank) {
        const bool off = rank < first || rank >= first + units;
        if (bw::StripeMask::word(first, units, rank) != (off ? ~0u : 0u)) return false;
      }
    }
  for (unsigned span = 16; span <= 1024; span *= 2) {
    for (unsigned stripe = 0; stripe < 64; stripe += 16) {
      for (unsigned count = 0; count <= 32; ++count) {
        const bw::Stripe tag{960, 15, count, true, true, 1};
        const auto part = bw::StripeMask::leader(tag.pack(), stripe, span);
        if (part.count != (stripe % span ? 0u : count) || part.start != tag.start) return false;
      }
    }
    for (unsigned row = 0; row < 1024; row += span) {
      const unsigned m = span >= 128 ? 128 : 64;
      for (unsigned r = 0; r < m; ++r) {
        const unsigned first = row / m * m;
        const auto lane = bw::Tensor<64>::lane((first + r) % 128);
        const bool disabled = first + r < row || first + r >= row + span;
        if (bw::StripeMask::word(row / 16 % 4, span / 16, lane / 32) != (disabled ? ~0u : 0u)) return false;
      }
    }
  }
  using B = fsla::ops::MatrixDescriptor;
  constexpr auto read = B::mn<0>(123, 73, 8).value;
  constexpr auto fold = B::mn<128>(6400, 512, 64).value;
  return (read >> 32) == 0x4008 && (read & 0xffffffffu) == 0x49007b && (fold >> 32) == 0x40004040
         && (fold & 0xffffffffu) == 0x2001900;
}

bool fold_turns() {
  bw::FoldStage stage{};
  unsigned n = 0;
  for (unsigned span = 16; span <= 1024; span *= 2) {
    const unsigned slabs = std::max(1u, span / 128);
    bw::FoldBurst job{};
    for (unsigned frame = 0; frame < 128; ++frame) {
      for (unsigned block = 0; block < slabs; ++block) {
        if (stage.index() != static_cast<int>(n % bw::kFoldStages)
            || stage.phase() != n / bw::kFoldStages % 2 || stage.first() != (n < bw::kFoldStages))
          return false;
        if (job.block != block || job.advance(slabs) != (block + 1 == slabs)) return false;
        stage.advance();
        ++n;
      }
    }
  }
  return true;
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
  for (unsigned row = 0; row < 1024; row += 64)
    for (unsigned unit = 0; unit < 16; ++unit)
      for (unsigned count = 0; count <= 32; ++count)
        for (unsigned flags = 0; flags < 8; ++flags) {
          const bw::Stripe tag{row, unit, count, bool(flags & 1), bool(flags & 2), flags >> 2};
          const auto x = bw::Stripe::unpack(tag.pack());
          if (x.row != row || x.start != unit || x.count != count || x.last != tag.last
              || x.more != tag.more || x.stream != tag.stream)
            return false;
        }
  return true;
}

//: Replay complete runs with unequal list lengths and empty destinations. Independent
//: producer sequences must match the expansion and issuer cursor even across header wrap.
bool ticket_runs() {
  for (unsigned capacity : {2u, 4u, 6u, 9u, 16u, 23u, 64u})
    for (unsigned tiles = 1; tiles <= 64; tiles *= 2)
      for (unsigned run = 1; run <= std::min(tiles, 4u); run *= 2) {
        const unsigned writers = tiles == run ? 1 : 2;
        const auto group = bw::Destination::make(run, capacity);
        const unsigned chunk = 16 * group.units;
        bw::Queue queues[2] = {bw::Queue::make(group.width()),
                               bw::Queue::make(group.width())};
        bw::Writers consumer{};
        for (unsigned w = 0; w < 8; ++w) {
          consumer.begin(writers);
          unsigned seen[64]{};
          for (unsigned first = 0; first < tiles; first += run) {
            const unsigned stream = first / run % writers;
            auto& queue = queues[stream];
            for (unsigned start = 0; start < run; start += group.lists) {
              unsigned left[4]{};
              for (unsigned j = 0; j < group.lists; ++j) {
                const unsigned tile = first + start + j;
                if (++seen[tile] != 1) return false;
                left[j] = w == 0 ? 0 : (tile * 173 + w * 129) % 1025;
              }
              bool residual;
              do {
                if (consumer.stream != static_cast<int>(stream)
                    || consumer.turn().sequence != queue.producer.sequence)
                  return false;
                residual = false;
                for (unsigned j = 0; j < group.lists; ++j) {
                  const unsigned count = std::min(left[j], chunk);
                  const unsigned at = queue.cursor + j * group.units;
                  if (at + (count + 15) / 16 > capacity) return false;
                  left[j] -= count;
                  residual |= left[j] != 0;
                }
                const bool more = residual || start + group.lists < run;
                const bool last = !more && first + writers * run >= tiles;
                consumer.advance(last, more);
                queue.advance();
              } while (residual);
            }
          }
          if (consumer.pending || std::count(seen, seen + tiles, 1u) != tiles) return false;
        }
      }
  return true;
}

//: Each token word belongs to exactly one worker for every legal job count.
bool read_stripes() {
  for (unsigned jobs = 1; jobs <= 64 * 8; ++jobs) {
    std::vector<unsigned> owners(jobs);
    for (unsigned worker = 0; worker < bw::kReaders; ++worker) {
      const auto assignment = bw::ReadJobs::assign(worker, jobs, 0);
      for (unsigned i = assignment.first; i < jobs; i += bw::kReaders) {
        for (unsigned lane = 0; lane < 32; ++lane) {
          if (!assignment.owns(lane)) continue;
          if (owners[i] & (1u << lane)) return false;
          owners[i] |= 1u << lane;
        }
      }
    }
    for (auto mask : owners)
      if (mask != ~0u) return false;
  }
  return true;
}

//: Four consecutive bytes of A map to two separated pairs of the image's K rows.
bool read_fragments() {
  for (unsigned tokens : {64u, 1088u, 262144u, 0x7fffffc0u})
    for (unsigned term = 0; term < 8; ++term)
      for (unsigned width = 16; width <= 256; width *= 2) {
        const bw::Axis axis{nullptr, width * 64, 0, 0, width - 1};
        for (unsigned t : {0u, 63u, tokens - 1}) {
          const auto tile = (std::uint64_t{term} * tokens + t) / 64;
          const auto expected = tile * width * 64 + (width - 16) * 64 + t % 64 * 16;
          if (axis.offset(t, width - 1, term * (tokens / 64)) != expected) return false;
        }
      }
  //: A K16 advance inside an aligned pair changes just the digit covering row bit four.
  for (unsigned shift = 0; shift <= 10; ++shift)
    for (unsigned width = 1; width <= 256; width *= 2) {
      if ((shift == 0 && width < 16) || (shift > 0 && shift < 4)) continue;
      const bw::Axis axis{nullptr, 256 * 64, 0, shift, width - 1};
      for (unsigned row = 0; row < 1024; row += 32) {
        const unsigned field = (256 - width) | axis.coordinate(row);
        const unsigned next = (256 - width) | axis.coordinate(row + 16);
        const auto a = axis.offset(63, field, 0) + (field & 15);
        const auto b = axis.offset(63, next, 0) + (next & 15);
        const auto increment = axis.coordinate(16) ? (shift == 0 ? 1024u : 1u) : 0u;
        if (a + increment != b) return false;
      }
    }
  using S = bw::Storage<Build, 1, 64>;
  for (unsigned row = 0; row < 1024; row += 16)
    for (unsigned rank = 0; rank < 4; ++rank)
      for (unsigned i = 0; i < 4; ++i)
        if (S::permute(row + 4 * rank + i) != row + 2 * rank + i % 2 + 8 * (i / 2)) return false;
  return true;
}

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
        const unsigned pos = t % 16;
        if (pos >= 16 || ids[unit * 16 + pos]) return false;
        ids[unit * 16 + pos] = t < count ? 17 + t * 3 : ~0u;
      }
      for (unsigned channels = 8; channels <= 3 * Share; channels += 8) {
        for (unsigned slice = 0; slice * Share < channels; ++slice) {
          for (unsigned u = 0; u < units; ++u) {
            const auto unit = (start + u) % capacity;
            unsigned seen[per_unit]{};
            for (unsigned lane = 0; lane < 32; ++lane) {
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
                const auto id = ids[unit * 16 + lane / lines + V::kRows * i];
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
        const auto row =
            static_cast<unsigned long long>(head / heads) * tokens * heads + head % heads;
        if (row <= 0x7fffffffu && stride.first(head, tokens) != row) return false;
      }
    }
  }
  return true;
}

bool queue_reuse() {
  for (unsigned size = 2; size <= 64; ++size)
    for (unsigned run : {1u, 2u, 4u}) {
      const auto group = bw::Destination::make(run, size);
      if (!group.lists || run % group.lists || group.width() * 2 > size) return false;
      for (unsigned width : {group.width(), 4u}) {
        if (2 * width > size) continue;
        auto q = bw::Queue::make(width);
        const unsigned depth = std::min(2u, size / width);
        std::vector<int> owners(size, -1);
        for (unsigned i = 0; i < 4096; ++i) {
          if (q.producer.index() != static_cast<int>(i % 2) || q.producer.phase() != i / 2 % 2
              || q.producer.first() != (i < depth) || q.cursor != (i % depth) * width)
            return false;
          for (unsigned u = q.cursor; u < q.cursor + width; ++u) {
            if (owners[u] != (i < depth ? -1 : static_cast<int>(i - depth))) return false;
            owners[u] = i;
          }
          q.advance();
        }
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
        if (!streams.pending || left[stream] <= 0
            || streams.turn().index() != (posted[stream] % fsla::plan::CarryLayout::kHeaders))
          return false;
        ++posted[stream];
        const bool more = left[stream] > 1 && left[stream] % 5 != 0;
        streams.advance(--left[stream] == 0, more);
        if (more && streams.stream != stream) return false;
      }
      if (streams.pending || left[0] || left[1]) return false;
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
      if (producer.index() != consumer.index() || producer.phase() == consumer.phase())
        return false;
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
  for (int lane = 0; lane < 128; ++lane) {
    if (T::lane(T::row(lane / 32, lane % 32)) != lane) return false;
    for (int step = 0; step < bw::kSteps; ++step)
      if (!store(lane, T::kFold + T::operand(step), 8, step)) return false;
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
  for (unsigned shift = 0; shift <= 10; ++shift)
    for (unsigned mask : {0u, 7u})
      for (unsigned row = 0; row < S::kLayout.leaves(); row += 32) {
        const unsigned a = S::image(row, 0, (row >> shift) & mask);
        const unsigned b = S::image(row + 16, 0, ((row + 16) >> shift) & mask);
        if (a + S::image_step(shift, mask) != b) return false;
        for (unsigned lane = 0; lane < 16; ++lane)
          for (unsigned k : {0u, 16u}) {
            const unsigned skew = ((row + k) >> shift) & mask;
            const auto line = S::image_line(row + k, skew) + S::image(lane, 0, 0);
            if (line != static_cast<unsigned>(S::image(row + k + lane, 0, skew))) return false;
          }
      }
  for (unsigned width = 16; width <= 256; width += 16)
    for (unsigned block = 0; block < width / 16; ++block)
      for (unsigned id = 0; id < 1024; ++id) {
        const auto offset = (id / 64) * width * 64 + block * 1024 + (id % 64) * 16;
        if (S::writer_line(id, width * 64, block) * 16 != offset) return false;
      }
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
          const int index = base + col + ((r + 3 * (first / 8 % 2)) & 7);
          if (lines.at(index) != (first + r) * S::kN + col) return false;
          banks |= 1 << (index % 8);
        }
        if (banks != 255) return false;
      }
    }
  }
  return true;
}

template <int Depth, int Share>
bool payload() {
  using S = bw::Storage<Build, Depth, Share>;
  using Tiles = typename S::Tiles;
  if (Tiles::template offset<bw::Payload>() != S::kLayout.image_bytes()) return false;
  if (Tiles::template kCount<bw::ReaderIds> != bw::kReaders * 32) return false;
  if (Tiles::template kCount<bw::WriterIds> != 2 * 2 * 8 * 16) return false;
  if (Tiles::template kCount<bw::Packets> * 16 != 4 * 2 * 32 * (16 + Depth * 4)) return false;
  //: The descriptor has zero base offset. Check every possible starting residue, both
  //: streams and the shared ones strip at every supported ring depth.
  constexpr unsigned period = 8 * Share * 2;
  for (unsigned start = 0; start < period; start += Tiles::kAlign) {
    const auto base = start + S::payload_skip(start);
    if (base < start || base % period || base - start > S::kLayout.payload_slack()) return false;
    for (int streams : {1, 2}) {
      for (int units = 1; units <= 8; units *= 2) {
        const int used = 2 * streams * units * S::kValueBytes;
        const auto rings = S::kLayout.partition(S::kLayout.fixed_bytes() + used, streams);
        if (S::ones(rings) != used) return false;
        for (int unit = 0; unit <= rings.writer_units[0] + rings.writer_units[1]; ++unit) {
          const unsigned strip = base + unit * S::kValueBytes;
          if (strip % period || strip + S::kValueBytes > start + Tiles::template kCount<bw::Payload>) return false;
        }
      }
    }
  }
  for (int writers : {1,2}) {
    for (int cap = S::kLayout.fixed_bytes(); cap <= S::kCapacity; ++cap) {
      const auto rings = S::kLayout.partition(cap, writers);
      const int room = cap - S::kLayout.fixed_bytes();
      const int step = writers * 2 * S::kValueBytes;
      if (room < step) {
        if (rings.writer_batch != 0) return false;
        continue;
      }
      int units = 1;
      while (units < 8 && step * units * 2 <= room) units *= 2;
      if (rings.writer_batch != 16 * units || rings.writer_units[0] != 2 * units
          || rings.writer_units[1] != (writers - 1) * 2 * units || rings.read_units != 14
          || S::ones(rings) != units * step || rings.remaining_bytes != room - units * step)
        return false;
    }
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
    if (!compaction() || !packed_slots() || !ticket_runs() || !read_stripes() || !fragments()
        || !handoff_counts() || !fold_turns() || !read_fragments() || !tensor_steps())
      return 8;
    return addressing<1, 32>({{1}, {16}, {0}, 16, 1}, 0, -1)
                   && addressing<2, 64>({{2}, {256, 256}, {0, 1}, 512, 2}, 0, 1)
                   && addressing<3, 32>({{3}, {16, 64, 128}, {0, 1, 2}, 1024, 1}, 0, 1)
                   && addressing<4, 64>({{4}, {256, 256, 256, 256}, {0, 1, 2, 3}, 512, 2}, 0, 1)
               ? 0
               : 5;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--queues")
    return value_rows() && queue_reuse() && writer_turns() ? 0 : 7;
  if (argc != 1) return 6;
  if (!generations<1>() || !generations<bw::kSteps>() || !generations<bw::kFoldStages>()
      || !generations<fsla::plan::CarryLayout::kHeaders>())
    return 4;
  if (!value_lines<32>() || !value_lines<64>()) return 9;
  if (!check<32>()) return 1;
  if (!check<64>()) return 2;
  std::puts("verified both shares");
  return 0;
}
