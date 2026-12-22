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
#include "carry/blackwell/list.cuh"
#include "carry/blackwell/read.cuh"
#include "carry/blackwell/storage.cuh"
#include "carry/blackwell/stream.cuh"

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
                  || box.target(row).row != static_cast<unsigned>(image))
                return false;
              if (box.local(row, box.fold) != box.local(image, box.read)) return false;
              if (box.target(row).reader != 0 || box.skew(image) != (row & box.skew_mask))
                return false;
              int line = S::image(image, 0, box.skew(image));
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
    plan.cluster[i] = plan.read_box[i] = plan.box[i];
    plan.fold.order[i] = plan.read.order[i] = i;
  }
  return placement<Depth, Share>(shape, plan);
}

//: A cluster's fold boxes and read boxes cut one cluster box two ways. Every leaf of the cluster
//: has one reader and one row of that reader's image, and the reader's own view finds the same leaf.
template <int Depth>
bool regions(Shape shape, fsla::plan::CarryPlan plan) {
  using Box = bw::Box<Depth>;
  const auto grid = bw::Grid::from(shape);
  unsigned members = 1, volume = 1;
  for (int i = 0; i < Depth; ++i) {
    members *= plan.cluster[i] / plan.box[i];
    volume *= plan.box[i];
  }
  unsigned long long leaves = 1;
  for (int i = 0; i < Depth; ++i) leaves *= shape.widths[i];
  const unsigned clusters = leaves / volume / members;
  for (unsigned cluster : {0u, clusters / 2, clusters - 1, clusters, 2 * clusters - 1}) {
    for (int slice = 0; slice < shape.parts; ++slice) {
      std::vector<int> seen(members * volume, -1);
      const auto block = [&](unsigned rank) {
        return ((cluster * shape.parts + slice) * members) + rank;
      };
      for (unsigned rank = 0; rank < members; ++rank) {
        const auto box = Box::at(grid, plan, block(rank));
        if (box.rank != rank || box.slice != static_cast<unsigned>(slice)
            || box.head != cluster / clusters)
          return false;
        for (unsigned row = 0; row < volume; ++row) {
          const auto leaf = box.target(row);
          if (leaf.reader >= members || leaf.row >= volume) return false;
          auto& cell = seen[leaf.reader * volume + leaf.row];
          if (cell != -1) return false;
          cell = static_cast<int>(box.in_head(grid, row));
          const auto reader = Box::at(grid, plan, block(leaf.reader)).read_view();
          const auto found = Box::flatten(reader.origin | reader.local(leaf.row, reader.read),
                                          grid.stored);
          if (found != box.in_head(grid, row)) return false;
        }
      }
      if (std::count(seen.begin(), seen.end(), -1)) return false;
    }
  }
  return true;
}

bool cluster_boxes() {
  fsla::plan::CarryPlan crossed{};
  crossed.fold.order[0] = crossed.read.order[1] = 1;
  crossed.fold.order[1] = crossed.read.order[0] = 0;
  const Shape wide{{2}, {256, 256}, {0, 1}, 512, 2};
  const auto run = [&](int b0, int b1, int c0, int c1, int r0, int r1) {
    crossed.box[0] = b0, crossed.box[1] = b1;
    crossed.cluster[0] = c0, crossed.cluster[1] = c1;
    crossed.read_box[0] = r0, crossed.read_box[1] = r1;
    return regions<2>(wide, crossed);
  };
  return run(32, 16, 32, 16, 32, 16) && run(32, 16, 64, 16, 64, 8) && run(32, 16, 256, 16, 256, 2)
         && run(16, 32, 128, 32, 128, 4) && run(32, 16, 256, 32, 256, 2)
         && run(32, 16, 128, 64, 64, 8);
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
  using I = bw::FoldIssuer<Build, 2, Share>;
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
        if (I::strip(base, unit % size).value != expected.value) return false;
      }
    }
  return true;
}

bool handoff_counts() {
  bw::Handoffs edges{};
  fsla::plan::CarrySlot slots[4]{};
  fsla::plan::CarryReadSlot groups[bw::kReadGroups]{};
  bool unique = true;
  for (int thread = 0; thread < 512; ++thread) {
    bw::for_each_handoff(edges, slots, groups, thread, [&](bw::Signal& signal, int arrivals) {
      if (signal) unique = false;
      signal = arrivals;
    });
  }
  if (!unique || edges.done != 1) return false;
  for (int members : {1, 2, 4, 8, 16}) {
    bw::for_each_image_handoff(edges, members, [](bw::Signal& signal, int arrivals) {
      signal = arrivals;
    });
    if (edges.image.ready != static_cast<bw::Signal>(8 * members)
        || edges.image.released != static_cast<bw::Signal>(members))
      return false;
  }
  for (const auto& half : edges.ring)
    for (const auto& stage : half)
      if (stage.ready != 4 || stage.released != 1) return false;
  for (const auto& block : edges.partial)
    if (block.ready != 1 || block.released != 4) return false;
  for (const auto& slab : edges.captured)
    if (slab != 4) return false;
  for (const auto& group : groups)
    if (group.ids_ready != 1 || group.released != bw::kWorkers + 1) return false;
  for (const auto& slot : slots)
    if (slot.header_ready != 2 || slot.values_ready != 64 || slot.released != bw::kWorkers + 1)
      return false;
  return true;
}

bool tensor_steps() {
  for (unsigned i = 0; i < 4096; ++i) {
    const unsigned sequence = i - 2048u;
    const bw::Header head{sequence};
    const bw::Ring operand{sequence, 0};
    if (head.index() != static_cast<int>(i % 2) || head.phase() != (i / 2) % 2) return false;
    if (bw::Tensor<64>::operand(operand.index() * bw::kBurst)
        != static_cast<int>((i % bw::kFoldStages) * 16))
      return false;
  }
  if (!operand_descriptors<32>() || !operand_descriptors<64>()) return false;
  //: A tile under a slab enables its own rows alone, a row's tensor lane its quarter's bit.
  for (unsigned members = 1; members <= 8; members *= 2)
    for (unsigned first = 0; first < 8; first += members) {
      const unsigned blocks = ((1u << members) - 1u) << first;
      for (unsigned row = 0; row < 128; ++row) {
        const unsigned lane = bw::Tensor<64>::lane(row);
        const unsigned word = bw::FoldIssuer<Build, 2, 64>::disabled(blocks, lane / 32);
        const bool outside = row / 16 < first || row / 16 >= first + members;
        if (((word >> (lane % 32)) & 1u) != unsigned(outside)) return false;
      }
    }
  using B = fsla::ops::MatrixDescriptor;
  constexpr auto read = B::mn<0>(123, 73, 8).value;
  constexpr auto fold = B::mn<128>(6400, 512, 64).value;
  return (read >> 32) == 0x4008 && (read & 0xffffffffu) == 0x49007b && (fold >> 32) == 0x40004040
         && (fold & 0xffffffffu) == 0x2001900;
}

//: The issuer and each half's workers count a (half, stage)'s uses alike over any mix of 128-row
//: and 64-row fold bursts and read groups of 1 to 16 bursts, the other half's group only counted.
//: A wait is sound when the parity a party holds is that of the uses the barrier has completed.
bool fold_turns() {
  bw::Ring issuer{}, worker[2] = {};
  unsigned uses[2][bw::kFoldStages] = {};
  unsigned state = 12345;
  const auto draw = [&](unsigned n) {
    state = state * 1664525u + 1013904223u;
    return (state >> 16) % n;
  };
  const auto use = [&](unsigned half) {
    const unsigned place = issuer.index();
    if (worker[half].index() != place) return false;
    if (issuer.phase(half, place) != (uses[half][place] & 1u)
        || worker[half].phase(half, place) != (uses[half][place] & 1u))
      return false;
    ++uses[half][place];
    issuer.used(half, place);
    worker[half].used(half, place);
    return true;
  };
  for (unsigned step = 0; step < 4096; ++step) {
    const unsigned kind = draw(3);
    const unsigned half = draw(2);
    if (kind == 0) {
      if (!use(0) || !use(1)) return false;
      issuer.advance();
      worker[0].advance();
      worker[1].advance();
    } else if (kind == 1) {
      if (!use(half)) return false;
      issuer.advance();
      worker[0].advance();
      worker[1].advance();
    } else {
      const unsigned bursts = 1 + draw(16);
      for (unsigned i = 0; i < bursts; ++i) {
        if (!use(half)) return false;
        issuer.advance();
        worker[half].advance();
      }
      worker[half ^ 1].sequence += bursts;
    }
  }
  return true;
}

//: A counting barrier: a phase completes on its count of arrivals, whoever makes them, and a
//: wait on a parity passes once the phase of that parity is behind.
struct Counted {
  int count, pending, phase;

  constexpr bool passed(unsigned parity) const { return (static_cast<unsigned>(phase) & 1u) != parity; }

  constexpr void arrive() {
    if (--pending == 0) {
      ++phase;
      pending = count;
    }
  }
};

//: One lane half's partial block over 64 groups: the issuer waits the block's release of the
//: use before, steps, and arrives on ready; each of the four lane quarters waits ready, loads
//: its rows if it has any, and arrives on released. The parties step in a random order. Every
//: arrival must land in the phase of its own use. `eager` is the refuted form, an empty quarter
//: letting the block go without waiting, which runs a group ahead.
bool partial_block(bool eager, unsigned seed) {
  constexpr int kUses = 64;
  Counted ready{1, 1, 0}, released{4, 4, 0};
  int issued = 0, quarter[4] = {};
  bool stepping = false, loaded[4] = {};
  unsigned state = seed, rows[kUses];
  const auto draw = [&](unsigned n) {
    state = state * 1664525u + 1013904223u;
    return (state >> 16) % n;
  };
  for (auto& r : rows) r = 1 + draw(64);
  int idle = 0;
  while (idle < 64) {
    const unsigned party = draw(5);
    bool moved = false;
    if (party == 4) {
      if (issued == kUses) {
      } else if (!stepping) {
        if (issued == 0 || released.passed(static_cast<unsigned>(issued - 1) & 1u))
          stepping = moved = true;
      } else {
        if (ready.phase != issued) return false;
        ready.arrive();
        ++issued;
        stepping = false;
        moved = true;
      }
    } else if (quarter[party] < kUses) {
      const int use = quarter[party];
      const bool live = rows[use] > 16 * party;
      if (!loaded[party]) {
        if ((eager && !live) || ready.passed(static_cast<unsigned>(use) & 1u)) loaded[party] = moved = true;
      } else {
        if (released.phase != use) return false;
        released.arrive();
        ++quarter[party];
        loaded[party] = false;
        moved = true;
      }
    }
    idle = moved ? 0 : idle + 1;
  }
  return issued == kUses && quarter[0] == kUses && quarter[1] == kUses && quarter[2] == kUses
         && quarter[3] == kUses;
}

//: A cluster's images over 12 windows: each CTA's eight workers wait their own image's credit of
//: the window before, store, and arrive on every image of the cluster; each CTA's issuer waits
//: its own image whole, reads, and credits every image. The parties of every CTA step in a random
//: order. Every arrival must land in its window's phase and nothing may stop.
bool exchange(int members, unsigned seed) {
  constexpr int kWindows = 12, kMost = 16;
  Counted ready[kMost], released[kMost];
  for (int c = 0; c < members; ++c) {
    ready[c] = {8 * members, 8 * members, 0};
    released[c] = {members, members, 0};
  }
  int worker[kMost][8] = {}, issuer[kMost] = {};
  bool stored[kMost][8] = {}, read[kMost] = {};
  unsigned state = seed;
  const auto draw = [&](unsigned n) {
    state = state * 1664525u + 1013904223u;
    return (state >> 16) % n;
  };
  int idle = 0;
  while (idle < 4096) {
    const int cta = static_cast<int>(draw(static_cast<unsigned>(members)));
    const unsigned party = draw(9);
    bool moved = false;
    if (party == 8) {
      const int window = issuer[cta];
      if (window == kWindows) {
      } else if (!read[cta]) {
        if (ready[cta].passed(static_cast<unsigned>(window) & 1u)) read[cta] = moved = true;
      } else {
        for (int r = 0; r < members; ++r) {
          if (released[r].phase != window) return false;
          released[r].arrive();
        }
        ++issuer[cta];
        read[cta] = false;
        moved = true;
      }
    } else if (worker[cta][party] < kWindows) {
      const int window = worker[cta][party];
      if (!stored[cta][party]) {
        if (window == 0 || released[cta].passed(static_cast<unsigned>(window - 1) & 1u))
          stored[cta][party] = moved = true;
      } else {
        for (int r = 0; r < members; ++r) {
          if (ready[r].phase != window) return false;
          ready[r].arrive();
        }
        ++worker[cta][party];
        stored[cta][party] = false;
        moved = true;
      }
    }
    idle = moved ? 0 : idle + 1;
  }
  for (int c = 0; c < members; ++c) {
    if (issuer[c] != kWindows) return false;
    for (int k = 0; k < 8; ++k)
      if (worker[c][k] != kWindows) return false;
  }
  return true;
}

bool exchange_turns() {
  for (int members : {1, 2, 4, 8, 16})
    for (unsigned seed = 1; seed <= 16; ++seed)
      if (!exchange(members, seed)) return false;
  return true;
}

bool partial_turns() {
  bool refuted = false;
  for (unsigned seed = 1; seed <= 64; ++seed) {
    if (!partial_block(false, seed)) return false;
    refuted = refuted || !partial_block(true, seed);
  }
  return refuted;
}

//: Replay votes with a carried prefix. Every eligible rank belongs to one bank and one lane.
//: A barrier as the card has it: a pending count, and a phase known only by its parity. A wait
//: for a phase passes whenever the parity in progress is the other one, so it is a wait for the
//: right use only for a party within a lap of the barrier; an arrival past the pending count is
//: a fault.
struct ParityBarrier {
  unsigned count, pending, phase;
  bool arrive(unsigned arrivals) {
    if (arrivals > pending) return false;
    pending -= arrivals;
    if (pending == 0) {
      pending = count;
      ++phase;
    }
    return true;
  }
  bool passes(unsigned use) const { return (phase & 1u) != (use & 1u); }
};

//: The fold's hand-offs on those barriers, stepped in a random order. Each lister lists its tiles
//: into batches, two of its own in turn, and ends a window with a last one. Every reader takes
//: the listers in turn to each one's last batch, so all number the bursts alike. Burst n is
//: copier n mod 4's: it takes the slot, accounts for the expanders the burst does not need and
//: makes it ready. An expander fills its own group's bursts and the issuer lets them go in order.
//: Bursts are listed further ahead than the slots reach, so a slot names the burst it holds: an
//: expander within a lap waits for the slot's release and then its readiness, one further ahead
//: reads the name again, and a lone group, which fills every burst, needs no name but waits for
//: its stages. No first use is tested for: a fresh barrier passes a wait for the phase before
//: its first. The copiers in rotation are no
//: more than the slots, so a copier's slot is its own from lap to lap. Each wait that passes is
//: held to what it stands for. Four variants must fail: `Hasty`, no expander waits for its
//: stages; `Early`, a lister does not wait for its batch's readers; `Blind`, no expander reads
//: the name; `Wide`, more copiers than slots.
enum class Fault { None, Hasty, Early, Blind, Wide };

bool stream_run(unsigned groups, unsigned bits, unsigned slabs, unsigned listers, Fault fault,
                unsigned seed) {
  constexpr unsigned kWindows = 6, kExpanders = 8, kStages = bw::kFoldStages, kMost = 1024;
  constexpr unsigned kReaders = bw::kReaders, kEach = 32, kListers = 2;
  constexpr unsigned kBatches = bw::Stream::Layout::kBatches;
  struct Listed {
    unsigned first, bursts;
    bool last;
  };
  struct Slot {
    ParityBarrier ready, filled, released;
    unsigned holds;
  };
  struct Reader {
    unsigned window, lister, batch[kListers], at, sequence, step, owed;
    bool open, freed;
  };
  const unsigned slots = 1u << bits, size = kExpanders / groups, turn = kStages / slabs;
  Listed listed[kListers][kEach] = {};
  ParityBarrier full[kListers][kBatches], freed[kListers][kBatches];
  Slot slot[bw::kBurstSlots];
  for (auto& lister : full)
    for (auto& barrier : lister) barrier = {1, 1, 0};
  for (auto& lister : freed)
    for (auto& barrier : lister) barrier = {kReaders, kReaders, 0};
  for (auto& one : slot) one = {{1, 1, 0}, {kExpanders, kExpanders, 0}, {1, 1, 0}, ~0u};
  const unsigned rotation = fault == Fault::Wide || slots > bw::kCopiers ? bw::kCopiers : slots;
  unsigned posted[kListers] = {}, closed[kListers] = {}, of[kListers][kMost];
  unsigned read[kListers][kEach] = {}, total[kListers] = {}, let_go = 0, all = 0;
  bool ready[kMost] = {};
  Reader reader[kReaders] = {};
  unsigned state = seed;
  const auto draw = [&](unsigned n) {
    state = state * 1664525u + 1013904223u;
    return (state >> 16) % n;
  };
  unsigned idle = 0;
  bool sound = true;
  while (idle < 16384 && sound) {
    const unsigned party = draw(kReaders + listers);
    bool moved = false;
    if (party >= kReaders) {
      const unsigned j = party - kReaders, b = posted[j], g = b % kBatches;
      if (closed[j] < kWindows && b < kEach
          && (fault == Fault::Early || freed[j][g].passes(b / kBatches - 1))) {
        sound &= b < kBatches || read[j][b - kBatches] == kReaders;
        const unsigned bursts = draw(24);
        const bool last = draw(3) != 0 || b + kWindows - closed[j] >= kEach;
        listed[j][b] = {total[j], bursts, last};
        for (unsigned k = 0; k < bursts; ++k) of[j][total[j]++] = draw(groups);
        closed[j] += last;
        ++posted[j];
        sound &= full[j][g].arrive(1);
        moved = true;
      }
    } else if (reader[party].owed != 0) {
      //: An expander's arrival is made a turn after its stripes, before it can wait again.
      sound &= slot[reader[party].owed - 1].filled.arrive(1);
      reader[party].owed = 0;
      moved = true;
    } else if (reader[party].window < kWindows) {
      auto& me = reader[party];
      const unsigned j = me.lister, b = me.batch[j], g = b % kBatches;
      if (!me.open) {
        if (full[j][g].passes(b / kBatches)) {
          sound &= posted[j] > b;
          me.open = moved = true;
        }
      } else if (const auto& batch = listed[j][b]; me.at < batch.bursts) {
        const bool copier = party < bw::kCopiers, issuer = party == kReaders - 1;
        const unsigned n = me.sequence + me.at, group = of[j][batch.first + me.at];
        const unsigned lap = n >> bits;
        auto& one = slot[n & (slots - 1)];
        all = n + 1 > all ? n + 1 : all;
        bool done = false;
        if (copier) {
          if (n % rotation != party) {
            done = true;
          } else if (me.step == 0) {
            if (one.released.passes(lap - 1)) {
              sound &= (n < slots || let_go > n - slots) && one.filled.arrive(kExpanders - size);
              one.holds = n;
              me.step = 1;
              moved = true;
            }
          } else {
            sound &= one.ready.arrive(1);
            ready[n] = done = true;
          }
        } else if (issuer) {
          if (one.filled.passes(lap)) {
            sound &= let_go == n && one.released.arrive(1);
            ++let_go;
            done = true;
          }
        } else if (group != (party - bw::kCopiers) / size) {
          done = true;
        } else if (me.step == 0) {
          const bool blind = groups == 1 || fault == Fault::Blind;
          moved = blind || n - one.holds <= slots;
          me.step = blind ? 2 : moved ? 1 : 0;
        } else if (me.step == 1) {
          if (one.released.passes(lap - 1)) {
            sound &= n < slots || let_go > n - slots;
            me.step = 2;
            moved = true;
          }
        } else if (me.step == 2) {
          //: The stages' barrier is asked beside the slot's own, before that one has answered.
          const unsigned back = turn < slots ? turn : slots, past = n - back;
          if (!me.freed && slot[past & (slots - 1)].released.passes(past >> bits)) {
            sound &= n < back || let_go > past;
            me.freed = moved = true;
          }
          if (one.ready.passes(lap)) {
            sound &= ready[n];
            me.step = 3;
            moved = true;
          }
        } else if (const unsigned past = n - (turn < slots ? turn : slots);
                   fault == Fault::Hasty || me.freed
                   || slot[past & (slots - 1)].released.passes(past >> bits)) {
          //: The stages this burst writes were last written by a burst let go.
          sound &= n < turn || let_go > n - turn;
          me.owed = (n & (slots - 1)) + 1;
          done = true;
        }
        if (done) {
          me.step = 0;
          me.freed = false;
        }
        me.at += done;
        moved |= done;
      } else {
        me.sequence += batch.bursts;
        me.at = 0;
        me.open = false;
        ++me.batch[j];
        ++read[j][b];
        sound &= freed[j][g].arrive(1);
        if (batch.last && ++me.lister == listers) {
          me.lister = 0;
          ++me.window;
        }
        moved = true;
      }
    }
    idle = moved ? 0 : idle + 1;
  }
  for (const auto& me : reader) sound &= me.window == kWindows && me.sequence == let_go;
  return sound && let_go == all;
}

bool stream_turns() {
  bool hasty = false, early = false, blind = false, wide = false;
  for (unsigned groups : {1u, 2u, 4u, 8u})
    for (unsigned slabs : {1u, 2u, 4u, 8u}) {
      if (groups > 1 && slabs > 1) continue;
      for (unsigned bits = 0; (1u << bits) <= bw::kBurstSlots; ++bits)
        for (unsigned seed = 1; seed <= 16; ++seed) {
          const unsigned listers = 1 + (seed & 1);
          if (!stream_run(groups, bits, slabs, listers, Fault::None, seed)) return false;
          hasty |= !stream_run(groups, bits, slabs, listers, Fault::Hasty, seed);
          early |= !stream_run(groups, bits, slabs, listers, Fault::Early, seed);
          blind |= !stream_run(groups, bits, slabs, listers, Fault::Blind, seed);
          wide |= !stream_run(groups, bits, slabs, listers, Fault::Wide, seed);
        }
    }
  return hasty && early && blind && wide;
}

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

//: A burst's word gives back its first row, its tokens and where they lie in the batch.
bool packed_bursts() {
  for (unsigned row = 0; row < 1024; row += 16)
    for (unsigned count = 0; count <= bw::kBurstTokens; ++count)
      for (unsigned at = 0; at < fsla::plan::CarryLayout::kBatchTokens; ++at) {
        const auto x = bw::BurstWord::unpack(bw::BurstWord{row, count, at}.pack());
        if (x.row != row || x.count != count || x.at != at) return false;
      }
  return true;
}

//: Each token word belongs to exactly one worker for every legal job count.
bool read_stripes() {
  for (unsigned jobs = 1; jobs <= 64 * 8; ++jobs) {
    std::vector<unsigned> owners(jobs);
    for (unsigned worker = 0; worker < bw::kListers; ++worker) {
      const auto assignment = bw::ReadJobs::assign(worker, jobs, 0);
      for (unsigned i = assignment.first; i < jobs; i += bw::kListers) {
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

//: A token's digit line is addressed by its tile, its digit block and its place in the tile.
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
  //: An advance of sixteen rows inside an aligned pair changes just the digit covering row bit four.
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

//: The walk visits the schedulers in turn, skips one once its last group has passed, and finds
//: each group in the slot and phase of that scheduler's own ring.
bool reader_turns() {
  bw::Readers walk{};
  bw::ReadTurn own[3]{};
  for (int window = 0; window < 40; ++window) {
    int left[3] = {1 + (window * 5 + 1) % 4, 1 + (window * 3) % 3, 1 + window % 5};
    walk.begin();
    int expect = 0;
    while (walk.pending) {
      const int s = walk.at;
      while (left[expect] == 0) expect = (expect + 1) % 3;
      if (s != expect || walk.turn().sequence != own[s].sequence) return false;
      if (walk.slot() != static_cast<unsigned>(s * 2 + own[s].index())) return false;
      own[s].advance();
      --left[s];
      walk.advance(left[s] == 0);
      expect = (s + 1) % 3;
    }
    if (left[0] || left[1] || left[2]) return false;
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
  for (int lane = 0; lane < 128; ++lane)
    if (!store(lane, T::kPartial, T::kN, lane)) return false;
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
        //: Consecutive sixteen-row runs start 2N+8 lines apart before skew.
        if (a + 2 * S::kN + 8 + ((16u >> shift) & mask) != b) return false;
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

template <int Depth, int Share>
bool payload() {
  using S = bw::Storage<Build, Depth, Share>;
  using Tiles = typename S::Tiles;
  if (Tiles::template offset<bw::Payload>() != S::kLayout.image_bytes()) return false;
  if (Tiles::template kCount<bw::ReaderIds> != bw::kReadGroups * 64) return false;
  if (Tiles::template kCount<bw::ReadSlots> != bw::kReadGroups) return false;
  if (Tiles::template kCount<bw::WriterIds> != 2 * 2 * 8 * 16) return false;
  if (Tiles::template kCount<bw::Packets> * 16 != bw::kWorkers * 2 * 32 * (16 + Depth * 4))
    return false;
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
          || rings.writer_units[1] != (writers - 1) * 2 * units || rings.read_units != 24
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
    if (!compaction() || !packed_bursts() || !read_stripes() || !fragments()
        || !handoff_counts() || !fold_turns() || !partial_turns() || !exchange_turns()
        || !stream_turns()
        || !read_fragments()
        || !tensor_steps()
        || !cluster_boxes())
      return 8;
    return addressing<1, 32>({{1}, {16}, {0}, 16, 1}, 0, -1)
                   && addressing<2, 64>({{2}, {256, 256}, {0, 1}, 512, 2}, 0, 1)
                   && addressing<3, 32>({{3}, {16, 64, 128}, {0, 1, 2}, 1024, 1}, 0, 1)
                   && addressing<4, 64>({{4}, {256, 256, 256, 256}, {0, 1, 2, 3}, 512, 2}, 0, 1)
               ? 0
               : 5;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--queues")
    return value_rows() && reader_turns() ? 0 : 7;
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
