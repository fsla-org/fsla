// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The fold's stream of bursts and its three roles (docs/guides/blackwell/carry.md).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "carry/blackwell/expand.cuh"
#include "carry/blackwell/handoff.cuh"
#include "carry/blackwell/launch.cuh"
#include "carry/blackwell/list.cuh"
#include "carry/blackwell/storage.cuh"
#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/warp.cuh"
#include "common/structure_switch.cuh"

namespace fsla::carry::blackwell {

//: FIXED by a burst's two strips of sixteen tokens.
inline constexpr unsigned kBurstTokens = 2 * plan::CarryLayout::kUnit;

//: A party's place in a ring of a run-time power-of-two depth: the entry it takes and the parity
//: of that entry's use, which is the phase of each of its barriers.
struct Lap {
  unsigned sequence, bits;

  __host__ __device__ constexpr unsigned index() const { return sequence & ((1u << bits) - 1); }

  __host__ __device__ constexpr unsigned phase() const { return (sequence >> bits) & 1u; }

  //: The parity of the entry's use before this one. On a fresh barrier it is the phase before the
  //: first, which a wait finds complete, so a first use needs no test of its own.
  __host__ __device__ constexpr unsigned before() const { return phase() ^ 1u; }

  __host__ __device__ constexpr void advance() { ++sequence; }
};

//: A burst in one word: its execution tile's first row, its tokens and its first id's place in
//: the batch.
struct BurstWord {
  unsigned row, count, at;

  __host__ __device__ constexpr unsigned pack() const { return row | (count << 10) | (at << 16); }

  __host__ __device__ static constexpr BurstWord unpack(unsigned word) {
    return {word & 1023u, (word >> 10) & 63u, word >> 16};
  }
};

//: A batch's header: its bursts, and whether it is its lister's last of the window.
struct BatchHeader {
  static constexpr unsigned kLast = 1u << 31;
  unsigned bursts;
  bool last;

  __host__ __device__ constexpr unsigned pack() const { return bursts | (last ? kLast : 0u); }

  __host__ __device__ static constexpr BatchHeader unpack(unsigned word) {
    return {word & ~kLast, (word & kLast) != 0};
  }
};

//: Which expanders an execution tile keeps in sync. A tile under 128 leaves covers `members`
//: consecutive 16-row blocks of a slab, so the eight expanders form `groups` groups and a tile's
//: group is its place in its slab; a tile of 128 leaves or more is one group over `slabs` slabs.
//: The slot ring's depth is what the value strips and the staged tile leave. The coefficient
//: ring holds `turn` bursts, a stage a slab each: with fewer than there are slots, an expander
//: waits for the burst that wrote its stages last before it writes them again.
struct Sync {
  unsigned span, member_bits, groups, slabs, bits, held, bytes, turn;

  //: `units` value strips and `spare` bytes are the plan's; a burst stages `bytes`.
  __host__ __device__ static Sync make(unsigned span, unsigned units, unsigned bytes,
                                       unsigned spare) {
    //: FIXED by the 128 rows of a slab.
    constexpr unsigned kRowBits = 7;
    const bool wide = (span >> kRowBits) != 0;
    const unsigned member_bits = wide ? 3u : blackwell::bits(span) - 4;
    const unsigned slabs = wide ? span >> kRowBits : 1u;
    //: The slots double while their strips and bytes fit: the first in the staged tile, and past
    //: the most it holds the others in the spare.
    unsigned depth = 0, held = 1;
#pragma unroll
    for (int slots = 2; slots <= kBurstSlots; slots *= 2) {
      const bool own = bytes * slots <= unsigned(plan::CarryLayout::kStagedBytes);
      held = own ? unsigned(slots) : held;
      depth += unsigned(kBurst * slots) <= units && (slots - held) * bytes <= spare;
    }
    const unsigned turn =
        wide ? unsigned(kFoldStages) >> (blackwell::bits(span) - kRowBits) : unsigned(kFoldStages);
    return {span, member_bits, unsigned(kGroups) >> member_bits, slabs, depth, held, bytes, turn};
  }

  __host__ __device__ constexpr unsigned members() const { return 1u << member_bits; }

  //: The copiers that take turns: as many as there are slots at most, so each keeps its slots.
  __host__ __device__ constexpr unsigned rotation() const {
    return 1u << bits < unsigned(kCopiers) ? 1u << bits : unsigned(kCopiers);
  }

  //: An expander's block is its lane quarter and lane half: rows 16 block to 16 block + 15.
  __host__ __device__ constexpr unsigned group_of_block(unsigned block) const {
    return block >> member_bits;
  }

  __host__ __device__ constexpr unsigned group_of_row(unsigned row) const {
    return ((row & 127u) >> 4) >> member_bits;
  }
};

//: Where a burst's digits sit in its slot, the same for the lister that copies them and the
//: expanders that read them: the 32 tokens' factors, a 512-byte pair of 16 x 16 byte matrices for
//: each 16-digit block of the batch level the tile spans, then 128 bytes for each 4-digit piece
//: of each other level it spans.
template <int Depth>
struct Staging {
  static constexpr unsigned kBlocks = 128, kBlock = 512, kPiece = 128;
  unsigned blocks, piece[Depth], pieces[Depth], bytes;

  __host__ __device__ static Staging make(const Fragment<Depth>& map) {
    Staging out{};
    const unsigned width = map.axis[0].mask + 1;
    out.blocks = (map.span < width ? map.span : width) >> 4;
    unsigned at = kBlocks + out.blocks * kBlock;
    static_for<Depth - 1>([&](auto i) {
      const auto& axis = map.axis[i + 1];
      const unsigned reach = map.span >> axis.shift;
      const unsigned extent = reach > axis.mask ? axis.mask + 1 : (reach ? reach : 1u);
      out.pieces[i + 1] = extent > 4 ? extent >> 2 : 1u;
      out.piece[i + 1] = at;
      at += out.pieces[i + 1] * kPiece;
    });
    out.bytes = at;
    return out;
  }

  //: The plan's spare bytes a slot may take: a tile of sixteen batch blocks alone, whose lines
  //: fill the staged tile at four slots.
  __host__ __device__ constexpr unsigned spare(const plan::CarryRings& rings) const {
    return blocks > unsigned(kGroups) ? static_cast<unsigned>(rings.remaining_bytes) : 0u;
  }
};

//: One reader's walk over the listed batches: every reader takes the listers in turn, each to its
//: last batch of the window, so all see the bursts in one order and number them alike.
template <class S>
struct BatchWalk {
  using Layout = plan::CarryLayout;
  Stream& stream;
  unsigned listers, taken, sequence;

  __device__ static BatchWalk open(Stream& stream, unsigned tiles) {
    return {stream, tiles < unsigned(Layout::kListers) ? tiles : unsigned(Layout::kListers), 0, 0};
  }

  //: `body(words, bursts, first)` reads one batch: its number, its bursts and the first's sequence.
  template <class Body>
  __device__ void window(unsigned lane, Body&& body) {
#pragma unroll 1
    for (unsigned lister = 0; lister < listers; ++lister) {
      bool last;
#pragma unroll 1
      do {
        //: A lister's batches are counted modulo the uses their barriers tell apart, two each.
        constexpr unsigned kUses = 2 * Layout::kBatches - 1;
        const unsigned shift = 8 * lister;
        const Lap lap{(taken >> shift) & kUses, Layout::kBatchBits};
        const unsigned number = lister * Layout::kBatches + lap.index();
        auto& batch = stream.batch[lister][lap.index()];
        ops::mbar_wait_suspended(ops::smem_addr(&batch.listed), lap.phase());
        const auto header = BatchHeader::unpack(
            ops::warp_uniform(ops::load_shared_u32(ops::smem_addr(stream.header) + number * 4)));
        body(number, header.bursts, sequence);
        sequence += header.bursts;
        last = header.last;
        taken = (taken + (1u << shift)) & (kUses * 0x01010101u);
        ops::warp_sync();
        ops::mbar_arrive_if(ops::smem_addr(&batch.freed), lane == 0);
      } while (!last);
    }
  }
};

//: A batch's burst words, a lane's two of the most sixty-four.
struct BurstWords {
  unsigned word[2];

  __device__ static BurstWords load(ops::SmemAddr words, unsigned lane) {
    return {ops::load_shared_u32(words + 4 * lane),
            ops::load_shared_u32(words + 4 * (lane + ops::kBallotLanes))};
  }

  __device__ unsigned at(unsigned burst) const {
    return ops::lane_broadcast(burst < ops::kBallotLanes ? word[0] : word[1],
                               burst & (ops::kBallotLanes - 1));
  }
};

//: A fold lister: every irregular thing of its tiles, each tile a window once. It turns a tile's
//: mask words into token ids and burst words and hands them over a batch at a time. The listers
//: own alternate groups of up to four neighbouring tiles, whose words lie side by side, and hand
//: each other nothing.
template <class Bt, int Depth, int Share, int Window>
struct FoldLister {
  using S = Storage<Bt, Depth, Share>;
  using L = Listing<Depth, Window, false>;
  using Layout = plan::CarryLayout;
  using Schedule = typename L::template Schedule<1>;
  static constexpr int kPages = Window / Layout::kPage;
  //: A batch holds a word for every burst of its tokens, an unfilled one a tile among them.
  static_assert(S::kLayout.leaves() / S::kUnit / Layout::kListers
                    + Layout::kBatchTokens / int(kBurstTokens)
                <= Layout::kBatchBursts);
  const L& list;
  Stream& stream;
  unsigned lister;
  Lap lap;
  unsigned used, bursts;
  ops::SmemAddr ids, words;

  //: Takes the lister's next batch, once every reader has left its last use.
  __device__ void open() {
    ops::mbar_wait_suspended(ops::smem_addr(&stream.batch[lister][lap.index()].freed),
                             lap.before());
    used = 0;
    bursts = 0;
  }

  //: Hands the open batch over.
  //: @region burst
  __device__ void close(bool last) {
    const unsigned number = lister * Layout::kBatches + lap.index();
    ops::store_shared_u32_if(ops::smem_addr(stream.header) + number * 4,
                             BatchHeader{bursts, last}.pack(), list.lane == 0);
    ops::warp_sync();
    ops::mbar_arrive_if(ops::smem_addr(&stream.batch[lister][lap.index()].listed), list.lane == 0);
    lap.advance();
  }

  //: The columns a load brings. FIXED by the registers a group's words hold: a word a page a
  //: masked level a column.
  template <int Masked>
  static constexpr int kColumns = Masked > 2 ? 2 : 4;

  //: The masked levels, first to last: each one's plane at the box's head, its row stride, and
  //: the shift that takes a tile's digit to its column.
  template <int Masked>
  struct Levels {
    const unsigned char* plane[Masked + 1];
    unsigned stride[Masked + 1], level[Masked + 1], shift[Masked + 1];
  };

  //: A lane's row of each page of one window at each masked level, and whether the page's row is
  //: the call's. A row past the call's last reads the last and counts for nothing, so no lane
  //: branches around a load.
  template <int Masked>
  struct Rows {
    const unsigned char* at[kPages][Masked + 1];
    unsigned live[kPages];
  };

  //: A group of tiles' words of one window: at each masked level the aligned words its tiles'
  //: columns fall in, and the first tile's place among them. A row of fewer columns than a load
  //: shares its load with its neighbours, so the place is the lane's own.
  template <int Masked>
  struct Words {
    unsigned word[kPages][Masked + 1][kColumns<Masked>], at[Masked + 1], live[kPages];
  };

  template <int Masked>
  __device__ Levels<Masked> levels() const {
    Schedule schedule;
    schedule.prepare(list, 1);
    Levels<Masked> out;
    static_for<Masked>([&](auto m) {
      unsigned found = 0;
      static_for<Depth>([&](auto i) {
        const bool masked = list.mask_base[i] != 0;
        if (masked && found == m) {
          out.stride[m] = schedule.stride[i];
          out.level[m] = i;
          out.plane[m] = reinterpret_cast<const unsigned char*>(list.mask_base[i])
                         + std::uint64_t{list.box.head * list.words} * schedule.stride[i];
        }
        found += masked;
      });
      out.shift[m] = digit(list.extent_bits, out.level[m]);
    });
    return out;
  }

  template <int Masked>
  __device__ Rows<Masked> rows(const Levels<Masked>& levels, unsigned begin) const {
    Rows<Masked> out;
    static_for<kPages>([&](auto p) {
      const unsigned row = (begin + p) * 32 + list.lane;
      const bool live = row < list.words;
      out.live[p] = live ? ~0u : 0u;
      static_for<Masked>([&](auto m) {
        out.at[p][m] =
            levels.plane[m] + std::uint64_t{live ? row : list.words - 1} * levels.stride[m];
      });
    });
    return out;
  }

  template <int Masked>
  __device__ Words<Masked> fetch(const Levels<Masked>& levels, const Rows<Masked>& rows,
                                 unsigned tile) const {
    const auto start = list.start(tile);
    Words<Masked> out;
    static_for<Masked>([&](auto m) {
      constexpr std::uint64_t kLoad = kColumns<Masked> * sizeof(unsigned);
      const std::uint64_t column = (digit(start, levels.level[m]) >> levels.shift[m]) * 4;
      //: A page is 32 rows, a whole number of loads: every page has the lane's one place.
      out.at[m] = static_cast<unsigned>(reinterpret_cast<std::uint64_t>(rows.at[0][m]) + column) / 4
                  % kColumns<Masked>;
      static_for<kPages>([&](auto p) {
        const auto word = reinterpret_cast<std::uint64_t>(rows.at[p][m]) + column;
        ops::load_global_words(reinterpret_cast<const void*>(word & ~(kLoad - 1)), out.word[p][m]);
      });
    });
    static_for<kPages>([&](auto p) { out.live[p] = rows.live[p]; });
    return out;
  }

  //: A tile's tokens of one window: a word a page of the lane's 32, the first token the highest
  //: bit (tokens are listed upwards, and neighbours' lines are copied as one), and each word's
  //: count.
  struct Tokens {
    unsigned word[kPages], held[kPages];
  };

  //: The bits a lane's tokens of a tile take. FIXED by a lane's 32 tokens a page of the window.
  static constexpr int kHeldBits = 8;
  static_assert(kPages * ops::kBallotLanes < 1 << kHeldBits);

  //: The rounds of a block. FIXED by a sparse tile's few tokens a word, which one block holds; a
  //: tile cut between batches is cut between blocks.
  static constexpr unsigned kRounds = 4;
  static_assert(Layout::kBatchTokens / (kPages * ops::kBallotLanes) % kRounds == 0);

  //: The rounds [from, to) of a tile into the open batch: a token a page a round, a lane's own
  //: after the `before` tokens of the lanes under it, so a lane stores with no vote. The run's
  //: burst words are one store, a burst a lane.
  //: @region rounds
  __device__ void emit(Tokens& tokens, const unsigned (&place)[kPages], unsigned before,
                       unsigned from, unsigned to, unsigned run, unsigned first, unsigned row) {
    const unsigned lane = list.lane;
    const auto batch = lap.index();
    ops::SmemAddr to_ids[kPages];
    static_for<kPages>([&](auto p) {
      to_ids[p] = ids + 4 * (batch * Layout::kBatchTokens + used + before + place[p]);
    });
    //: A block's stores differ by fixed offsets alone, so no store waits to have its address read
    //: before the next one's is formed. A round past `to` stores nothing.
    unsigned round = from;
#pragma unroll 1
    while (true) {
      static_for<kRounds>([&](auto r) {
        static_for<kPages>([&](auto p) {
          const bool live = tokens.held[p] > round + unsigned(r);
          const auto bit = ops::last_set(tokens.word[p]);
          ops::store_shared_u32_if(
              to_ids[p] + 4 * unsigned(r),
              first + static_cast<unsigned>(p) * Layout::kPage + lane * 32 + 31 - bit, live);
          tokens.word[p] ^= live ? 1u << bit : 0u;
        });
      });
      round += kRounds;
      if (round >= to) break;
      static_for<kPages>([&](auto p) { to_ids[p] = to_ids[p] + 4 * kRounds; });
    }
    const unsigned behind = lane * kBurstTokens;
    const unsigned left = run > behind ? run - behind : 0u;
    ops::store_shared_u32_if(
        words + 4 * (batch * Layout::kBatchBursts + bursts + lane),
        BurstWord{row, min(left, unsigned(kBurstTokens)), used + behind}.pack(), left != 0);
    used += run;
    bursts += (run + kBurstTokens - 1) / kBurstTokens;
  }

  //: A tile the open batch has no room for takes the next. One larger than a batch is cut by
  //: rounds, a batch a run.
  __device__ void split(Tokens& tokens, unsigned all, unsigned most, unsigned first, unsigned row) {
    constexpr unsigned kRoom = Layout::kBatchTokens;
    if (used != 0) {
      close(false);
      open();
    }
    const unsigned stride = all <= kRoom ? most : kRoom / (kPages * ops::kBallotLanes);
    unsigned from = 0;
#pragma unroll 1
    while (true) {
      const unsigned to = min(from + stride, most);
      unsigned place[kPages], mine = 0;
      static_for<kPages>([&](auto p) {
        place[p] = mine;
        mine += min(tokens.held[p], to) - min(tokens.held[p], from);
      });
      unsigned before, run;
      ops::lane_place<kHeldBits>(list.lane, mine, before, run);
      emit(tokens, place, before, from, to, run, first, row);
      from = to;
      if (from >= most) break;
      close(false);
      open();
    }
  }

  __device__ void tile(Tokens& tokens, unsigned first, unsigned row) {
    unsigned place[kPages], mine = 0, deepest = 0;
    static_for<kPages>([&](auto p) {
      place[p] = mine;
      mine += tokens.held[p];
      deepest = max(deepest, tokens.held[p]);
    });
    const unsigned most = static_cast<unsigned>(ops::lane_max(static_cast<int>(deepest)));
    unsigned before, all;
    ops::lane_place<kHeldBits>(list.lane, mine, before, all);
    if (used + all <= unsigned(Layout::kBatchTokens))
      emit(tokens, place, before, 0, most, all, first, row);
    else
      split(tokens, all, most, first, row);
  }

  //: The tokens of a group's tile `step`, whose digits differ from the group's first by `delta`.
  template <int Masked>
  __device__ Tokens tokens(const Levels<Masked>& levels, const Words<Masked>& words,
                           Digits delta) const {
    Tokens out;
    unsigned pick[Masked + 1];
    static_for<Masked>([&](auto m) {
      pick[m] = words.at[m] | (digit(delta, levels.level[m]) >> levels.shift[m]);
    });
    static_for<kPages>([&](auto p) {
      unsigned valid = words.live[p];
      static_for<Masked>([&](auto m) {
        const auto& word = words.word[p][m];
        unsigned mine = pick[m] & 1 ? word[1] : word[0];
        if constexpr (kColumns<Masked> > 2)
          mine = pick[m] & 2 ? (pick[m] & 1 ? word[3] : word[2]) : mine;
        valid &= mine;
      });
      out.word[p] = ops::reverse_bits(valid);
      out.held[p] = ops::bit_count(valid);
    });
    return out;
  }

  //: The lister's tiles, window by window, a group's words in one set of loads. The next group's
  //: are asked for once the last tile of this one has taken its own, and land while it is listed.
  //: @region fold_lists
  template <int Masked>
  __device__ void run(int windows) {
    const auto masked = levels<Masked>();
    const unsigned tiles = static_cast<unsigned>(list.tiles),
                   group = min(1u << group_bits(tiles), unsigned(kColumns<Masked>));
    unsigned begin = 0;
    auto window = rows(masked, 0);
    auto words = fetch(masked, window, lister * group);
#pragma unroll 1
    for (int w = 0; w < windows; ++w) {
      open();
      const unsigned first = begin * Layout::kPage;
      begin += kPages;
#pragma unroll 1
      for (unsigned base = lister * group; base < tiles; base += Layout::kListers * group) {
#pragma unroll 1
        for (unsigned step = 0; step < group; ++step) {
          const auto delta = list.box.local(step * list.span, list.box.fold);
          auto mine = tokens(masked, words, delta);
          if (step + 1 == group) {
            unsigned after = base + Layout::kListers * group;
            if (after >= tiles) {
              after = lister * group;
              window = rows(masked, begin);
            }
            words = fetch(masked, window, after);
          }
          tile(mine, first, (base + step) * static_cast<unsigned>(list.span));
        }
      }
      close(true);
    }
  }

  //: The tiles of a group: four, or the fewer that leave every lister one.
  __host__ __device__ static constexpr unsigned group_bits(unsigned tiles) {
    return tiles >= 4u * Layout::kListers ? 2u : tiles >= 2u * Layout::kListers ? 1u : 0u;
  }

  //: A lister past the box's tiles has no batches: every reader skips it.
  __device__ static void produce(const Arguments& args, unsigned block, Stream& stream, int windows,
                                 int lane, unsigned lister) {
    const auto list = L::open(args, Box<Depth>::at(args.grid, *args.record, block), lane);
    if (lister >= static_cast<unsigned>(list.tiles)) return;
    FoldLister self{list,
                    stream,
                    lister,
                    {0, Layout::kBatchBits},
                    0,
                    0,
                    ops::taken_here(S::listed_ids(lister * Layout::kBatches)),
                    ops::taken_here(S::burst_words(lister * Layout::kBatches))};
    int masked = 0;
    static_for<Depth>([&](auto i) { masked += list.mask_base[i] != 0; });
    uniform_switch<Depth + 1>(masked, [&](auto levels) { self.template run<levels>(windows); });
  }
};

//: A copier of the fold: burst n is copier n mod 4's whole, its values, its factors and its
//: digits, copied at fixed offsets into the burst's slot and arriving as the copies land. It
//: takes the slot from its last burst, and accounts for the expanders the burst does not need.
template <class Bt, int Depth, int Share, int Window>
struct FoldCopier {
  using S = Storage<Bt, Depth, Share>;
  using V = ValueLayout<Share>;
  using L = Listing<Depth, Window, false>;
  using Layout = plan::CarryLayout;
  const L& list;
  Stream& stream;
  Fragment<Depth> map;
  Staging<Depth> staging;
  const float* writer;
  const unsigned char* values;
  unsigned pitch;
  bool channel;
  Sync sync;
  typename S::StagedSlots slots_at;
  unsigned copier;

  //: A tile spans one to sixteen of the batch level's blocks, a power of two: the case is the
  //: power. FIXED by the 256 digits a level has at most.
  static constexpr int kBlockCases = 5;
  static_assert(1 << (kBlockCases - 1) == Layout::kMaxDigitLines);

  //: The burst's value rows: consecutive lanes copy adjacent 16-byte lines, and a tail row or a
  //: channel past the call's is zero.
  //: @region value_strips
  __device__ void strips(ops::SmemAddr ids, unsigned unit, unsigned count) const {
    const unsigned lane = list.lane;
    constexpr int kLines = 2 * V::kCopies;
    const auto dst = S::payload(unit * S::kValueBytes);
    const auto row = [&](auto k) {
      return (k / V::kCopies) * S::kUnit + lane / V::kLines + (k % V::kCopies) * V::kRows;
    };
    unsigned token[kLines];
    static_for<kLines>(
        [&](auto k) { token[k] = ops::load_shared_u32_if(ids + 4 * row(k), row(k) < count); });
    static_for<kLines>([&](auto k) {
      constexpr unsigned part = k / V::kCopies, copy = k % V::kCopies;
      ops::stage_run_if<16>(dst + part * S::kValueBytes + V::line(lane, copy) * 16,
                            values + std::uint64_t{token[k]} * pitch, row(k) < count && channel);
    });
  }

  //: The burst's factors and digits: a lane its token's, a line for each of the batch level's
  //: blocks and a piece for each four digits of every other level. A token's place in a level's
  //: plane is one word (a plane stays under 4 GiB).
  //: @region digit_strips
  template <int Blocks>
  __device__ void digits(ops::SmemAddr slot, ops::SmemAddr ids, unsigned row,
                         unsigned count) const {
    const unsigned lane = list.lane;
    const bool live = lane < count;
    const unsigned token = ops::load_shared_u32_if(ids + 4 * lane, live);
    const auto place = [&](const Axis& axis) {
      return (token >> 6) * axis.pitch + (token & 63) * 16;
    };
    ops::stage_run_if<4>(slot + lane * 4, writer + token, live);
    const auto& batch = map.axis[0];
    const unsigned first = digit(list.box.origin, batch.level) | (batch.coordinate(row) & ~15u);
    const auto* line = batch.data + place(batch) + (first >> 4) * Axis::kBlockBytes;
    const auto to = slot + Staging<Depth>::kBlocks + lane * 16;
    static_for<Blocks>([&](auto k) {
      ops::stage_run_if<16>(to + k * Staging<Depth>::kBlock, line + k * Axis::kBlockBytes, live);
    });
    static_for<Depth - 1>([&](auto i) {
      const auto& axis = map.axis[i + 1];
      const unsigned low = (digit(list.box.origin, axis.level) | axis.coordinate(row)) & ~3u;
      const auto* pieces = axis.data + place(axis);
#pragma unroll 1
      for (unsigned p = 0; p < staging.pieces[i + 1]; ++p) {
        const unsigned d = low + 4 * p;
        ops::stage_run_if<4>(slot + staging.piece[i + 1] + p * Staging<Depth>::kPiece + lane * 4,
                             pieces + (d >> 4) * Axis::kBlockBytes + (d & 12), live);
      }
    });
  }

  //: A copier with no turn still counts among each batch's readers.
  __device__ void idle(int windows) const {
    auto walk = BatchWalk<S>::open(stream, list.tiles);
#pragma unroll 1
    for (int w = 0; w < windows; ++w) walk.window(list.lane, [](unsigned, unsigned, unsigned) {});
  }

  //: The copier's bursts of every window. The next burst's word is asked for before this
  //: burst's copies.
  //: @region copies
  template <int Case>
  __device__ void bursts(int windows) {
    const unsigned lane = list.lane;
    const auto ids = ops::taken_here(S::listed_ids(0));
    const auto words = ops::taken_here(S::burst_words(0));
    const auto slots = ops::taken_here(ops::smem_addr(stream.slot));
    const auto holds = ops::taken_here(ops::smem_addr(stream.holds));
    const unsigned rotation = sync.rotation();
    const bool absent = lane < kGroups - sync.members();
    auto walk = BatchWalk<S>::open(stream, list.tiles);
#pragma unroll 1
    for (int w = 0; w < windows; ++w)
      walk.window(lane, [&](unsigned number, unsigned bursts, unsigned first) {
        const auto page = ids + number * Layout::kBatchTokens * 4;
        unsigned burst = (copier - first) & (rotation - 1);
        if (burst >= bursts) return;
        const auto listed = BurstWords::load(words + number * Layout::kBatchBursts * 4, lane);
        auto here = BurstWord::unpack(listed.at(burst));
#pragma unroll 1
        while (true) {
          const Lap lap{first + burst, sync.bits};
          burst += rotation;
          const auto next = BurstWord::unpack(listed.at(burst & (Layout::kBatchBursts - 1)));
          const auto slot = slots + lap.index() * unsigned(sizeof(BurstSlot));
          //: The slot's last burst was this copier's own, so its parity is this burst's to wait on.
          ops::mbar_wait_suspended(slot + offsetof(BurstSlot, released), lap.before());
          ops::store_shared_u32_if(holds + 4 * lap.index(), lap.sequence, lane == 0);
          ops::warp_sync();
          ops::mbar_arrive_if(slot + offsetof(BurstSlot, filled), absent);
          strips(page + here.at * 4, kBurst * lap.index(), here.count);
          digits<1 << Case>(slots_at.template at<((1 << Case) > kGroups)>(lap.index()),
                            page + here.at * 4, here.row, here.count);
          ops::mbar_arrive_landed(slot + offsetof(BurstSlot, ready));
          if (burst >= bursts) break;
          here = next;
        }
      });
  }

  __device__ static void run(const Arguments& args, unsigned block, Stream& stream, int windows,
                             int lane, unsigned copier) {
    const auto box = Box<Depth>::at(args.grid, *args.record, block);
    const auto list = L::open(args, box, lane);
    const auto& rings = args.record->rings;
    const auto map = Fragment<Depth>::open(args, args.write, args.record->fold, box, box.fold, 1);
    const auto staging = Staging<Depth>::make(map);
    const unsigned column = V::column(box.slice, lane);
    const bool channel = column < static_cast<unsigned>(args.channels);
    const auto* values = args.values
                         + std::uint64_t{args.batch.first(box.head, args.tokens)}
                               * static_cast<unsigned>(args.channels)
                         + (channel ? column : 0u);
    const auto sync = Sync::make(map.span, rings.writer_units[0] + rings.writer_units[1],
                                 staging.bytes, staging.spare(rings));
    FoldCopier self{
        list,
        stream,
        map,
        staging,
        args.write_factor + std::uint64_t{box.head} * static_cast<unsigned>(args.tokens),
        reinterpret_cast<const unsigned char*>(values),
        args.batch.heads * static_cast<unsigned>(args.channels) * unsigned(sizeof(*args.values)),
        channel,
        sync,
        S::staged_slots(rings, sync.held, sync.bytes),
        copier};
    if (copier >= self.sync.rotation()) return self.idle(windows);
    uniform_switch<kBlockCases>(static_cast<int>(blackwell::bits(staging.blocks)),
                                [&](auto blocks) { self.template bursts<blocks>(windows); });
  }
};

//: An expander of the fold: it finds its own sync group's bursts in a batch by one ballot, expands
//: its sixteen rows of each in every slab of the tile from the burst's slot, and arrives once.
template <class Bt, int Depth, int Share>
struct FoldExpander {
  using S = Storage<Bt, Depth, Share>;
  using T = Tensor<Share>;
  Stream& stream;
  Fragment<Depth> map;
  Staging<Depth> staging;
  Sync sync;
  typename S::StagedSlots slots_at;
  Digits origin;
  unsigned rank, member, group, lane;
  ops::TensorAddress start;
  BatchWalk<S> walk;

  __device__ static FoldExpander open(const Arguments& args, Box<Depth> box, Stream& stream,
                                      unsigned rank, unsigned member, unsigned lane,
                                      unsigned base) {
    const auto map = Fragment<Depth>::open(args, args.write, args.record->fold, box, box.fold, 1);
    const auto staging = Staging<Depth>::make(map);
    const auto& rings = args.record->rings;
    const auto sync = Sync::make(map.span, rings.writer_units[0] + rings.writer_units[1],
                                 staging.bytes, staging.spare(rings));
    return {stream,
            map,
            staging,
            sync,
            S::staged_slots(rings, sync.held, sync.bytes),
            box.origin,
            rank,
            member,
            sync.group_of_block(rank + kGroupWarps * member),
            lane,
            {base + (rank << 21) + T::kFold},
            BatchWalk<S>::open(stream, (1u << args.grid.volume) >> blackwell::bits(map.span))};
  }

  //: How an expander's sixteen rows go through a burst's slabs: `blocks` of the batch level,
  //: innermost, one or, where the tile has sixteen, two; by `near` digits of the one level the
  //: next bit of the slab lies in; by `rest` of the levels beyond.
  struct Cut {
    int blocks, near, rest;

    __host__ __device__ constexpr int slabs() const { return blocks * near * rest; }
  };

  //: Form 0 is a tile under a slab, whose groups share the ring; the others are whole slabs.
  static constexpr int kForms = T::kSlabs == 8 ? 12 : 7;

  __host__ __device__ static constexpr Cut cut(int form) {
    constexpr Cut kCuts[] = {{1, 1, 1}, {1, 1, 1}, {2, 1, 1}, {1, 2, 1}, {2, 2, 1}, {1, 4, 1},
                             {1, 2, 2}, {2, 4, 1}, {2, 2, 2}, {1, 8, 1}, {1, 2, 4}, {1, 4, 2}};
    return kCuts[form];
  }

  //: The level the slab's first bit past the batch level lies in, and the digits of it the slabs
  //: go through.
  struct Near {
    int level, digits;
  };

  __device__ Near near() const {
    //: FIXED by the 128 rows of a slab.
    constexpr unsigned kRowBits = 7;
    const unsigned bit = kRowBits + (staging.blocks > unsigned(kGroups));
    const unsigned end = blackwell::bits(map.span);
    Near out{0, 1};
    static_for<Depth - 1>([&](auto i) {
      const auto& axis = map.axis[i + 1];
      const unsigned top = axis.shift + blackwell::bits(axis.mask + 1);
      const unsigned past = top < end ? top : end;
      if (axis.shift <= bit && bit < past) out = {static_cast<int>(i), 1 << (past - bit)};
    });
    return out;
  }

  __device__ int form() const {
    if (sync.groups != 1) return 0;
    const int blocks = staging.blocks > unsigned(kGroups) ? 2 : 1, digits = near().digits;
    int out = 0;
    static_for<kForms - 1>([&](auto i) {
      constexpr Cut kCut = cut(i + 1);
      if (kCut.blocks == blocks && kCut.near == digits
          && kCut.slabs() == static_cast<int>(sync.slabs))
        out = i + 1;
    });
    return out;
  }

  //: One of the levels outside the batch: where its digit lies in a row, its digit at the box,
  //: and its pieces in a slot.
  struct Outer {
    unsigned shift, mask, origin, piece;

    __host__ __device__ constexpr unsigned at(unsigned row) const {
      const unsigned d = (row >> shift) & mask;
      return piece + (d >> 2) * Staging<Depth>::kPiece + (d & 3);
    }
  };

  //: The levels outside the batch, the near one first, and where in a slot this expander's byte
  //: of each lies, a digit each.
  template <int Form>
  struct Shape {
    Outer level[Depth];
    unsigned near[cut(Form).near], rest[cut(Form).rest][Depth];
  };

  template <int Form>
  __device__ Shape<Form> shape() const {
    constexpr Cut kCut = cut(Form);
    const auto row = [&](int outer) {
      const unsigned block = unsigned(outer * kCut.blocks * kGroups) + rank + kGroupWarps * member;
      return (block * S::kUnit) & (map.span - 1);
    };
    const int first = near().level;
    Shape<Form> out;
    static_for<Depth - 1>([&](auto j) {
      const int from = j == 0 ? first : (j <= first ? j - 1 : int(j));
      static_for<Depth - 1>([&](auto i) {
        const auto& axis = map.axis[i + 1];
        if (i == from)
          out.level[j] = {axis.shift, axis.mask, digit(origin, axis.level), staging.piece[i + 1]};
      });
    });
    if constexpr (Depth > 1)
      static_for<kCut.near>([&](auto n) { out.near[n] = out.level[0].at(row(n)); });
    if constexpr (Depth > 2)
      static_for<kCut.rest>([&](auto r) {
        static_for<Depth - 2>(
            [&](auto j) { out.rest[r][j] = out.level[j + 1].at(row(r * kCut.near)); });
      });
    return out;
  }

  //: A lane's byte of each level at the tile's first digit. A tile of fewer than four digits of a
  //: level starts inside its piece.
  struct Reach {
    ops::SmemAddr at[Depth];
  };

  template <int Form>
  __device__ static Reach reach(ops::SmemAddr mine, const Shape<Form>& shape, unsigned row) {
    Reach out;
    static_for<Depth - 1>([&](auto j) {
      const auto& level = shape.level[j];
      out.at[j] = mine + ((level.origin | ((row >> level.shift) & level.mask)) & 3);
    });
    return out;
  }

  //: This expander's sixteen rows of a burst in every slab of its tile. Once a burst: the
  //: token's factor, and the batch level's bytes, widened. Once a digit: the other levels' bytes.
  //: Once a pair of near and rest digits: their product, rounded to a pair. Once a slab: the
  //: coefficients and their two stripes.
  //: A token past the burst's is zero.
  //: @region coefficients
  template <int Form>
  __device__ void fill(ops::SmemAddr slot, const Reach& reach, const Shape<Form>& shape,
                       ops::TensorAddress to) const {
    constexpr Cut kCut = cut(Form);
    constexpr int kBlocks = kCut.blocks, kStripes = kBurst;
    //: FIXED by the byte's widening: a byte as a subnormal's bits times 2^127 is it times 2^-6.
    constexpr unsigned kWiden = 0x7f007f00u;
    constexpr float kScale = 64.0f;
    const auto byte = [](ops::SmemAddr at) { return byte_value(ops::load_shared_u8(at)); };
    const float factor = ops::load_shared_f32(slot + lane * 4) * kScale;
    float near[kCut.near], rest[kCut.rest];
    static_for<kCut.near>([&](auto n) {
      near[n] = factor;
      if constexpr (Depth > 1) near[n] *= byte(reach.at[0] + shape.near[n]);
    });
    static_for<kCut.rest>([&](auto r) {
      static_for<(Depth > 2 ? Depth - 2 : 0)>([&](auto j) {
        const float value = byte(reach.at[j + 1] + shape.rest[r][j]);
        rest[r] = j == 0 ? value : rest[r] * value;
      });
    });

    unsigned bytes[kBlocks][kStripes][4];
    static_for<kBlocks>([&](auto b) {
      const unsigned block =
          (rank + kGroupWarps * member + unsigned(b) * kGroups) & (staging.blocks - 1);
      const auto line =
          slot + Staging<Depth>::kBlocks + block * Staging<Depth>::kBlock + (lane % 16) * 16;
      static_for<kStripes>([&](auto k) {
        const auto words = ops::load_byte_matrix_transposed(line + unsigned(k) * 256);
        const auto low = ops::byte_pairs(words.x), high = ops::byte_pairs(words.y);
        bytes[b][k][0] = ops::mul_bf16x2(low.x, kWiden);
        bytes[b][k][1] = ops::mul_bf16x2(low.y, kWiden);
        bytes[b][k][2] = ops::mul_bf16x2(high.x, kWiden);
        bytes[b][k][3] = ops::mul_bf16x2(high.y, kWiden);
      });
    });

    static_for<kCut.near * kCut.rest>([&](auto o) {
      float product = near[o % kCut.near];
      if constexpr (Depth > 2) product *= rest[o / kCut.near];
      const auto packed = ops::pack_bf16x2(product, ops::lane_xor(product, 1));
      static_for<kStripes>([&](auto k) {
        const int token = k * S::kUnit + 4 * static_cast<int>(lane % 4);
        const auto x = ops::lane_broadcast(packed, token);
        const auto y = ops::lane_broadcast(packed, token + 2);
        static_for<kBlocks>([&](auto b) {
          const auto& w = bytes[b][k];
          ops::write_tensor_stripe(to + T::operand((o * kBlocks + b) * kStripes + k),
                                   {ops::mul_bf16x2(w[0], x), ops::mul_bf16x2(w[1], y),
                                    ops::mul_bf16x2(w[2], x), ops::mul_bf16x2(w[3], y)});
        });
      });
    });
  }

  //: Bursts are listed further ahead than the slots reach, and a barrier tells its phase by parity
  //: alone, so a wait on a slot is a burst's only once the slot is within a lap of it. The slot
  //: names the burst it holds. Further behind than a lap no barrier can be waited on, and the
  //: warp naps for less than the bursts between take, so it never oversleeps its own. A slot no
  //: burst has held is named one before the first.
  __device__ void follow(Lap lap) const {
    //: FIXED by the shortest burst the ring turns over, some 130 ns: a nap lasts twice its length
    //: at most.
    constexpr unsigned kNapPerBurst = 64;
    const auto name = ops::smem_addr(stream.holds) + 4 * lap.index();
    const unsigned slots = 1u << sync.bits;
#pragma unroll 1
    while (true) {
      const unsigned behind =
          lap.sequence - unsigned(ops::warp_uniform(ops::load_shared_u32(name)));
      if (behind <= slots) break;
      ops::nap((behind - slots) * kNapPerBurst);
    }
    ops::mbar_wait_suspended(ops::smem_addr(&stream.slot[lap.index()].released), lap.before());
  }

  //: The stripes of the burst before are in tensor memory and its slot told so. `owed` is that
  //: slot's barrier, or none.
  __device__ void settle(ops::SmemAddr owed) const {
    ops::tensor_writes_done();
    ops::before_tensor_handoff();
    ops::warp_sync();
    ops::mbar_arrive_if(owed, lane == 0 && owed != 0);
  }

  //: One burst: its slot's operands landed and its stages let go, its rows of every slab. A lone
  //: group fills every burst, so the ring never leaves it behind nor it the ring. The stages are
  //: fewer than the slots: a burst's were last a burst's `turn` before, whose slot is within a lap
  //: once this one's own is. Both barriers are asked before either is waited for, and the burst
  //: before is settled between, ahead of every wait that could be on its own steps. Returns the
  //: barrier this burst owes.
  template <int Form>
  __device__ ops::SmemAddr burst(unsigned sequence, unsigned word, const Shape<Form>& shape,
                                 ops::SmemAddr owed) const {
    const auto here = BurstWord::unpack(word);
    const Lap lap{sequence, sync.bits};
    auto& slot = stream.slot[lap.index()];
    if constexpr (Form == 0) {
      settle(owed);
      follow(lap);
    }
    const unsigned slots = 1u << sync.bits;
    const Lap last{sequence - (sync.turn < slots ? sync.turn : slots), sync.bits};
    const auto ready = ops::smem_addr(&slot.ready);
    const auto released = ops::smem_addr(&stream.slot[last.index()].released);
    const int landed = ops::mbar_ask(ready, lap.phase());
    const int freed = ops::mbar_ask(released, last.phase());
    const auto digits = slots_at.template at<(cut(Form).blocks > 1)>(lap.index());
    const auto reached = reach<Form>(digits + lane * 4, shape, here.row);
    const auto to =
        start + (member << 20) + T::operand(((sequence * sync.slabs) & (kFoldStages - 1)) * kBurst);
    if constexpr (Form != 0) settle(owed);
    ops::mbar_wait_asked(landed, ready, lap.phase());
    ops::mbar_wait_asked(freed, released, last.phase());
    ops::after_tensor_handoff();
    fill<Form>(digits, reached, shape, to);
    return ops::smem_addr(&slot.filled);
  }

  //: One window's bursts of this expander's group.
  //: @region fold_expand
  template <int Form>
  __device__ void window(const Shape<Form>& shape) {
    walk.window(lane, [&](unsigned number, unsigned bursts, unsigned first) {
      const auto listed = BurstWords::load(S::burst_words(number), lane);
      ops::SmemAddr owed = 0;
#pragma unroll 1
      for (unsigned base = 0; base < bursts; base += ops::kBallotLanes) {
        const unsigned mine = base == 0 ? listed.word[0] : listed.word[1];
        unsigned left = ops::lane_ballot(
            base + lane < bursts && sync.group_of_row(BurstWord::unpack(mine).row) == group);
#pragma unroll 1
        while (left) {
          const unsigned at = static_cast<unsigned>(ops::last_set(left & (0u - left)));
          left &= left - 1;
          owed = burst<Form>(first + base + at, ops::lane_broadcast(mine, static_cast<int>(at)),
                             shape, owed);
        }
      }
      settle(owed);
    });
  }

  __device__ void run(int windows) {
    uniform_switch<kForms>(form(), [&](auto f) {
      const auto shaped = shape<f>();
#pragma unroll 1
      for (int w = 0; w < windows; ++w) window<f>(shaped);
    });
  }
};

//: The issuer of the fold: the bursts in their one order, each waited once, stepped into every
//: slab of its tile with the tile's rows enabled, and let go when its last step is done.
template <class Bt, int Depth, int Share>
struct FoldIssuer {
  using S = Storage<Bt, Depth, Share>;
  using T = Tensor<Share>;
  Stream& stream;
  Sync sync;
  BatchWalk<S> walk;
  ops::TensorAddress base;
  ops::MatrixDescriptor values;
  ops::TensorInstruction instruction;

  __device__ static FoldIssuer open(const Arguments& args, unsigned block, Stream& stream,
                                    unsigned tensor) {
    const auto box = Box<Depth>::at(args.grid, *args.record, block);
    const auto map = Fragment<Depth>::open(args, args.write, args.record->fold, box, box.fold, 1);
    const auto& rings = args.record->rings;
    const auto staging = Staging<Depth>::make(map);
    const auto sync = Sync::make(map.span, rings.writer_units[0] + rings.writer_units[1],
                                 staging.bytes, staging.spare(rings));
    const unsigned strips = (S::payload(0) & 0x3ffffu) >> 4;
    const unsigned ones = strips + S::ones(rings) / 16;
    return {stream,
            sync,
            BatchWalk<S>::open(stream, (1u << args.grid.volume) >> blackwell::bits(map.span)),
            {tensor},
            ops::MatrixDescriptor::mn<Share * 2>(strips, ones - strips, Share),
            ops::TensorInstruction::bf16<T::kN>(kGroups * S::kUnit)};
  }

  //: Only the low word changes: its two fields count lines to the strip and to the ones tile.
  __host__ __device__ static constexpr ops::MatrixDescriptor strip(ops::MatrixDescriptor start,
                                                                   unsigned unit) {
    constexpr unsigned kStep = (S::kValueBytes / 16) * (1u - (1u << 16));
    return {(start.value & 0xffffffff00000000ull)
            | (static_cast<unsigned>(start.value) + unit * kStep)};
  }

  //: A quarter's disable word: its low sixteen lanes are block `quarter`, its high sixteen block
  //: `quarter + 4`; a block outside the tile's is disabled. `blocks` has a bit for each of the
  //: tile's.
  __host__ __device__ static constexpr unsigned disabled(unsigned blocks, unsigned quarter) {
    const unsigned both = ((blocks >> quarter) * 0x1001u) & 0x10001u;
    return ~0u - both * 0xffffu;
  }

  //: One burst's steps, their operands formed while the slot's barrier answers. Its slabs are a
  //: straight block: consecutive slabs of the state, consecutive stages of the ring, which a
  //: burst never wraps.
  template <int Slabs>
  __device__ void burst(unsigned sequence, unsigned word, bool issuer) const {
    const auto here = BurstWord::unpack(word);
    const Lap lap{sequence, sync.bits};
    auto& slot = stream.slot[lap.index()];
    const auto filled = ops::smem_addr(&slot.filled);
    const int asked = ops::mbar_ask(filled, lap.phase());
    const unsigned blocks = ((1u << sync.members()) - 1u) << ((here.row & 127u) >> 4);
    const uint4 mask = {disabled(blocks, 0), disabled(blocks, 1), disabled(blocks, 2),
                        disabled(blocks, 3)};
    const auto b = strip(values, kBurst * lap.index());
    const auto a =
        base + T::kFold + T::operand(((sequence * unsigned(Slabs)) & (kFoldStages - 1)) * kBurst);
    const auto d = base + (here.row >> 7) * T::kN;
    const auto next = strip(b, 1);
    const int first = issuer, second = issuer && here.count > S::kUnit;
    ops::mbar_wait_asked(asked, filled, lap.phase());
    ops::after_tensor_handoff();
    static_for<Slabs>([&](auto slab) {
      const auto from = a + T::operand(slab * kBurst), to = d + slab * T::kN;
      ops::tensor_mma_if(to, from, b, instruction, mask, first);
      ops::tensor_mma_if(to, from + T::operand(1), next, instruction, mask, second);
    });
    ops::commit_tensor(ops::smem_addr(&slot.released), issuer);
  }

  //: One window's bursts, in order.
  //: @region fold_issue
  template <int Slabs>
  __device__ void window(unsigned lane, bool issuer) {
    walk.window(lane, [&](unsigned number, unsigned bursts, unsigned first) {
      if (bursts == 0) return;
      const auto listed = BurstWords::load(S::burst_words(number), lane);
      auto word = listed.at(0);
      unsigned at = 0;
#pragma unroll 1
      while (true) {
        const unsigned sequence = first + at;
        ++at;
        //: The next burst's word is asked for a burst ahead.
        const auto next = listed.at(at & (S::Layout::kBatchBursts - 1));
        burst<Slabs>(sequence, word, issuer);
        if (at >= bursts) break;
        word = next;
      }
    });
  }

  //: A tile is one slab or less, or a power of two of them, up to the state's.
  __device__ void run(int windows, unsigned lane, bool issuer) {
    constexpr int kForms = T::kSlabs == 8 ? 4 : 3;
    uniform_switch<kForms>(static_cast<int>(blackwell::bits(sync.slabs)), [&](auto power) {
#pragma unroll 1
      for (int w = 0; w < windows; ++w) window<(1 << power)>(lane, issuer);
    });
  }
};

}  // namespace fsla::carry::blackwell
