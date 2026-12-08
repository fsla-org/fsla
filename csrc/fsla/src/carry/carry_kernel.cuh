// THE CARRY'S CTA -- hand CUDA: one CTA a multiprocessor, a box of one batch-head's leaves for the call. Design of record: docs/specs/kernels/carry.md, its
// supply docs/specs/kernels/carry-supply.md, its tiles docs/specs/kernels/carry-execution-tile.md.
//
// BUILT SO FAR (the rebuild's first stage): THE SKELETON -- the roles and their register split, the shared layout sized from the plan at run time, the rings and
// their barriers -- and THE SUPPLY whole. The folds and the readout are STUBS that take each slot in order and release it at once (they hold no state and add
// nothing), so the supply is measured alone and its slots are checked exactly (tests/unit/test_carry_supply.py reads what the stubs hand out).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "carry/carry_stamps.cuh"
#include "common/ops.cuh"
#include "common/smem_layout.cuh"
#include "common/stamp_rows.cuh"
#include "plan/carry_plan.h"

namespace fsla {
namespace carry {
namespace detail {

using ops::SmemAddr;
using plan::CarryPlan;
using plan::kCarryMaxLevels;
using plan::kPlanLevelSides;
using plan::kPlanRead;
using plan::kPlanSides;
using plan::kPlanWrite;

//: FIXED by the launch shape (docs/specs/kernels/carry.md#launch-shape): two fold warpgroups, a readout warpgroup and a four-warp supply, the multiprocessor's
//: whole register file at 128 a thread before the roles split it
inline constexpr int kThreads = 512, kLanes = 32, kGroupWarps = 4;
inline constexpr int kFoldWarp = 0, kReadWarp = 2 * kGroupWarps, kSupplyWarp = 3 * kGroupWarps;

//: FIXED by the ruled rings (2026-12-07): a ring a supply warp -- the write side's two (the folds'), then the read side's two (the readout's) -- each warp owning
//: whole lists, so no supply warp hands anything to another
inline constexpr int kRings = 3, kSideRings = 2;

//: FIXED by the step: a slot is 64 listed tokens, four steps of 16 (docs/specs/kernels/carry-supply.md)
inline constexpr int kSlotTokens = 64;

//: FIXED by the barriers' tile: the most slots a ring holds; a ring's depth is what the budget leaves, up to it (docs/specs/kernels/carry.md#ring-depth)
inline constexpr int kMostDepth = 16;

//: FIXED by the bundle (docs/specs/interface/bundle.md): a level's rows are 16-digit blocks, a token's 16 digits a 16-byte line, 64 tokens a tile
inline constexpr int kLineBytes = 16, kRowTokens = 64, kPlaneBytes = kSlotTokens * kLineBytes;

//: A SLOT'S WORD, beside its copies: its listed count, its tile's place among the box's tiles of its side, and its flags
//: FIXED by the warp: a slot's word is a line a lane stores a field of, 4 bytes a lane (its three fields the first three lanes')
inline constexpr int kWordBytes = 128;
//: FIXED by the step's widest swizzle: a slot is whole 128-byte lines
inline constexpr int kSlotGrain = 128;
inline constexpr std::uint32_t kTileEnds = 1u, kWindowEnds = 2u;

//: FIXED by the stamps, no card's fact: the entries a warp's row holds beyond warpline's head, and the windows stamped, the call's middle ones (a record
//: of every window is too heavy to store); a mark the row has no room for is counted and not stored (docs/specs/measurement/stamps.md)
inline constexpr std::uint32_t kStampCap = 1020;
//: FIXED by the stamps' rows, no card's fact: the windows a row has room for
inline constexpr int kStampedWindows = 4;

//: A WARP'S STAMPS, by the arm's stamp level (the call's descriptor's `stamp`, docs/specs/measurement/stamps.md): warpline's cursor over its row above
//: none; at none, every distributed arm's, a cursor that stamps nothing, so a phase's mark is the one text at every level
struct Unstamped {
  __device__ void mark(std::uint32_t) const {}
};

template <int STAMP>
using Stamps = std::conditional_t<(STAMP > 0), warpline::Cursor<kStampCap>, Unstamped>;

//: FIXED by the carve (docs/specs/kernels/carry-carve.md#channel-share): the wider of the two channel shares
inline constexpr int kWideShare = 64;

//: A PHASE'S BEGINNING on the warp's row (carry_stamps.cuh's sites), in a stamped window: the COARSE set, every stamped arm's
template <int STAMP>
__device__ __forceinline__ void phase(Stamps<STAMP>& stamps, sites::Site site, bool stamped) {
  if (stamped) stamps.mark(warpline::id(warpline::kPhaseBegin, site));
}

//: A DETAIL MARK (the level detail's alone): a step inside a phase, read while the kernel is climbed; nothing at coarse or none
template <int STAMP>
__device__ __forceinline__ void step(Stamps<STAMP>& stamps, sites::Site site, bool stamped) {
  if constexpr (STAMP > 1) {
    if (stamped) stamps.mark(warpline::id(warpline::kPhaseBegin, site));
  } else {
    (void)stamps, (void)site, (void)stamped;
  }
}

//: whether `window` is one of the call's stamped windows, its middle ones
__device__ __forceinline__ bool stamped_window(int window, int windows) {
  return static_cast<unsigned>(window - (windows - kStampedWindows) / 2)
         < static_cast<unsigned>(kStampedWindows);
}

//: THE REGISTER SPLIT a thread at a channel share (docs/specs/kernels/carry.md#register-split)
template <int SHARE>
inline constexpr int kFoldRegisters = SHARE == kWideShare ? 184 : 192;
template <int SHARE>
inline constexpr int kReadRegisters = SHARE == kWideShare ? 80 : 64;
//: FIXED by the launch shape's split: the supply's registers a thread at either share
inline constexpr int kSupplyRegisters = 64;

//: THE LAUNCH'S FACTS, the call's shape's alone: the plan is read from the workspace on the device
struct Args {
  //: the bundle's routing rows, a side a level: uint8 [heads, T / 64, width / 16, 64, 16], the read side's heads the query heads
  const std::uint8_t* rows[kPlanSides][kCarryMaxLevels];
  //: the write side's scales a level, fp32 [B H_w, T]; the values, bf16 [B, T, H_w, d_v]
  const float* scales[kCarryMaxLevels];
  const std::uint16_t* values;
  //: the planning launch's workspace: the record, then a region a masked level-side (its byte offset, -1 where the level-side is dense)
  const std::uint8_t* workspace;
  std::int64_t region[kPlanLevelSides];
  std::int64_t tokens, words;
  int width_bits[kCarryMaxLevels];
  //: the state's leaf order: `order[k]` the level at place `k`, the last the storage-innermost
  int order[kCarryMaxLevels];
  int levels, read_heads, write_heads, batch, dv, windows;
  //: the grid: a slice's CTAs are every batch-head's boxes
  int boxes, slices;
  //: THE STUBS' RECORD (the supply's test alone): where a ring's first consumer copies each slot it takes, `dump_bytes` a (CTA, ring); null in a run
  std::uint8_t* dump;
  std::int64_t dump_bytes;
};

//: A SIDE'S EXECUTION TILES over the CTA's box, and its slot
struct Side {
  int tile[kCarryMaxLevels];
  //: the box's first range a level (its first digit over the tile's extent), the tiles the box holds on it and a tile index's stride on it (the last level fastest)
  int first[kCarryMaxLevels];
  int count[kCarryMaxLevels];
  int stride[kCarryMaxLevels];
  //: every extent is a power of two: a tile's, the tiles a level's and a tile index's stride, as shifts
  int tile_bits[kCarryMaxLevels];
  int stride_bits[kCarryMaxLevels];
  int tiles;
  //: the routing lines a token (a level's 16-digit blocks under the tile, at least one), the slot's parts' offsets and its bytes, the ring's depth
  int lines;
  int routing_at, scales_at, index_at, word_at, slot_bytes, depth;
};

//: THE CTA'S GEOMETRY, every thread's alike: its place in the grid, each side's tiles, and the room's layout
struct Geometry {
  int slice, head, box;
  Side side[kPlanSides];
  //: the write side's rings: a tile of two M blocks or more is both warpgroups' (`split`: one ring both read), a tile of one block its half's
  //: warpgroup's (a ring a fold, by the folds' half on the level the folds' box halves)
  bool split;
  int half_level;
  //: on the level the folds halve: a tile index's stride and half the tiles, as shifts
  int half_stride_bits, half_bits;
  //: a ring's place in the slots' tile
  int ring_at[kRings];
  int pieces;
};

//: A RING'S TABLE of its own tiles, a row a tile in the ring's order, written once a call (`table_ring`): a level's range words' address for the CTA's
//: first head of the side (null where the level-side is dense), the tile's first 16-digit block on the level, and the tile's place among the box's
inline constexpr int kRowBytes = 64, kRowBlocks = 32, kRowTile = 48;
//: FIXED by the box: a ring holds at most 64 tiles (a 1,024-leaf box of 16-leaf read tiles)
inline constexpr int kRingTiles = 64;

//: A RING'S FACTS, a block of shared memory its supply warp writes once a call (`write_facts`): what the windows' loop needs of the call and the plan.
//: A phase loads its own at its top (`fact`), so none is held in a register across another phase (docs/specs/kernels/carry-supply.md)
namespace fact_at {
//: a level's: the routing rows' and the scales' addresses at the CTA's first head of the side, a row tile's bytes (the level's 16-digit blocks), a
//: head's rows' bytes, a read head's step in its range words (bytes) and the routing planes under the tile
inline constexpr int kLevel = 32, kRows = 0, kScales = 8, kTileBytes = 16, kHeadBytes = 20,
                     kHeadWords = 24, kUnder = 28;
//: the values' address at the CTA's batch-head and slice, a token's stride, the pieces of a line that are the head's own, and the slot's parts
inline constexpr int kValues = kCarryMaxLevels * kLevel, kStride = kValues + 8,
                     kCopied = kStride + 4;
inline constexpr int kSlotBytes = kCopied + 4, kRoutingAt = kSlotBytes + 4,
                     kScalesAt = kRoutingAt + 4;
inline constexpr int kIndexAt = kScalesAt + 4, kWordAt = kIndexAt + 4;
//: FIXED by the warp: the block is two lines a lane stores a word of (the levels', the call's)
inline constexpr int kBytes = 256;
}  // namespace fact_at

//: THE CTA'S SHARED MEMORY (docs/specs/kernels/carry.md#shared-memory): every tenant but the slots a named tile of a size the arm decides
struct Bars;
struct Facts;
struct Tables;
struct Lists;
struct Jobs;
struct Image;
struct Slots;

//: a ring's facts block; a row of a ring's table; a ring's list buffer, the held tokens (a slot's at most) and one head's list of a window behind
//: them
struct alignas(128) FactBlock {
  unsigned char bytes[fact_at::kBytes];
};

struct alignas(64) TableRow {
  unsigned char bytes[kRowBytes];
};

//: a slot's job, the helper's: the slot, its tile's row, its count, its window, its flags
struct alignas(128) JobCell {
  std::uint32_t words[kLanes];
};

template <int WINDOW>
struct alignas(128) ListBuffer {
  std::uint16_t tokens[kSlotTokens + WINDOW];
};

//: RUN-TIME TILE Slots: TENANTS the rings' slots, a ring after a ring, each slot its value lines, routing planes, scales or reader indices and word;
//: DECIDED BY the plan's tiles a side (the routing planes a token) and the bytes the fixed tiles leave, which set a slot's size and a ring's depth;
//: NOT COMPILE TIME BECAUSE the plan is made on the device a call, so a slot's size is known only there
template <class Bt, int LEVELS, int SHARE, int WINDOW>
using CarrySmem =
    SmemLayout<Bt, 1, Fixed<Bars, std::uint64_t, kRings * kMostDepth * 3>,
               Fixed<Facts, FactBlock, kRings>, Fixed<Tables, TableRow, kRings * kRingTiles>,
               Fixed<Lists, ListBuffer<WINDOW>, kRings>, Fixed<Jobs, JobCell, kRings * kMostDepth>,
               Fixed<Image, std::uint16_t, 2 * 128 * 128>, Rest<Slots, unsigned char>>;

//: THE TILES' PLACES, every thread's alike: the fixed tiles' first elements and the slots' tile
struct Shared {
  std::uint64_t* bars;
  SmemAddr facts, tables, lists, jobs;
};

//: a ring's side: the write side's rings first
__device__ __forceinline__ int side_of(int ring) {
  return ring < kSideRings ? kPlanWrite : kPlanRead;
}

//: A TILE'S DIGIT on a level: its place among the box's tiles on it
__device__ __forceinline__ int tile_digit(const Side& s, int tile, int level) {
  return (tile >> s.stride_bits[level]) & (s.count[level] - 1);
}

//: THE WRITE SIDE'S RINGS in use (docs/specs/kernels/carry.md#rings): one both folds read where a tile is both warpgroups', else one a fold
__device__ __forceinline__ int write_rings(const Geometry& g) { return g.split ? 1 : kSideRings; }

//: A SLOT'S PARTS for a side whose tile has `lines` routing planes a token: the write side's value lines, the routing planes, the write side's
//: scales, the read side's reader indices, the word; whole 128-byte lines
struct SlotParts {
  int routing_at, scales_at, index_at, word_at, bytes;
};

template <int LEVELS, int SHARE>
constexpr SlotParts slot_parts(int side, int lines) {
  SlotParts p{};
  p.routing_at = side == kPlanWrite ? kSlotTokens * SHARE * 2 : 0;
  p.scales_at = p.routing_at + lines * kPlaneBytes;
  p.index_at = p.scales_at + (side == kPlanWrite ? LEVELS * kSlotTokens * 4 : 0);
  p.word_at = p.index_at + kSlotTokens * 2;
  p.bytes = (p.word_at + kWordBytes + kSlotGrain - 1) / kSlotGrain * kSlotGrain;
  return p;
}

//: FIXED by the contract's widest level, 256 digits: the most routing planes a tile has, that level whole and a plane each other level
template <int LEVELS>
inline constexpr int kMostLines = 256 / kLineBytes + LEVELS - 1;

//: @region entry
//: THE GEOMETRY of CTA `cta` from the plan's record: the box by the state's leaf order, each side's tiles, the slots and the rings' depths over `room` bytes
template <int LEVELS, int SHARE, int WINDOW>
__device__ __forceinline__ Geometry geometry_of(const Args& a, const CarryPlan& plan, int cta,
                                                int room) {
  Geometry g{};
  //: EVERY EXTENT IS A POWER OF TWO (a level's width, a box's and a tile's extents, the boxes a head), so a place is shifts and masks; a head has
  //: at most two slices (the 64-channel share of a head of at most 128 channels)
  const int heads = a.batch * a.write_heads;
  const int in_grid = cta >> ops::first_set(static_cast<std::uint32_t>(a.boxes));
  g.slice = in_grid >= heads ? 1 : 0;
  g.head = in_grid - g.slice * heads;
  g.box = cta & (a.boxes - 1);

  //: the box's start a level, the levels taken in the state's order: a level's place is selected, never indexed at run time
  int box_bits[kCarryMaxLevels] = {}, level_bits[kCarryMaxLevels] = {}, start[kCarryMaxLevels] = {};
#pragma unroll
  for (int l = 0; l < LEVELS; ++l) {
    box_bits[l] = ops::first_set(static_cast<std::uint32_t>(plan.box[l]));
    level_bits[l] = a.width_bits[l] - box_bits[l];
  }
  int rest = g.box;
#pragma unroll
  for (int k = LEVELS - 1; k >= 0; --k) {
    const int l = a.order[k];
    int bits = 0, shift = 0;
#pragma unroll
    for (int j = 0; j < LEVELS; ++j) {
      bits = l == j ? level_bits[j] : bits;
      shift = l == j ? box_bits[j] : shift;
    }
    const int value = (rest & ((1 << bits) - 1)) << shift;
#pragma unroll
    for (int j = 0; j < LEVELS; ++j) start[j] = l == j ? value : start[j];
    rest >>= bits;
  }

  g.pieces = SHARE * 2 / kLineBytes;
  g.half_level = 0;
  g.split = false;
#pragma unroll
  for (int l = 0; l < LEVELS; ++l) {
    if (plan.fold_box[l] != plan.box[l]) {
      g.half_level = l;
      g.split = plan.fold_tile[l] > plan.fold_box[l];
    }
  }

  int slots_bytes = 0;
#pragma unroll
  for (int side = 0; side < kPlanSides; ++side) {
    Side& s = g.side[side];
    s.lines = 0;
    int stride_bits = 0;
#pragma unroll
    for (int l = LEVELS - 1; l >= 0; --l) {
      const int tile = side == kPlanWrite ? plan.fold_tile[l] : plan.read_tile[l];
      const int tile_bits = ops::first_set(static_cast<std::uint32_t>(tile));
      s.tile[l] = tile;
      s.tile_bits[l] = tile_bits;
      s.first[l] = start[l] >> tile_bits;
      s.count[l] = 1 << (box_bits[l] - tile_bits);
      s.stride_bits[l] = stride_bits;
      s.stride[l] = 1 << stride_bits;
      stride_bits += box_bits[l] - tile_bits;
      s.lines += tile > kLineBytes ? tile / kLineBytes : 1;
    }
    s.tiles = 1 << stride_bits;
    const SlotParts parts = slot_parts<LEVELS, SHARE>(side, s.lines);
    s.routing_at = parts.routing_at;
    s.scales_at = parts.scales_at;
    s.index_at = parts.index_at;
    s.word_at = parts.word_at;
    s.slot_bytes = parts.bytes;
    slots_bytes += (side == kPlanWrite ? write_rings(g) : 1) * s.slot_bytes;
  }
#pragma unroll
  for (int l = 0; l < LEVELS; ++l) {
    const Side& w = g.side[kPlanWrite];
    g.half_stride_bits = g.half_level == l ? w.stride_bits[l] : g.half_stride_bits;
    g.half_bits = g.half_level == l ? box_bits[l] - w.tile_bits[l] - 1 : g.half_bits;
  }

  //: THE RINGS IN USE at one depth: the slots the tile holds, up to the barriers' (at least one: the entry's assert), counted, not divided
  int depth = 0;
#pragma unroll
  for (int d = 1; d <= kMostDepth; ++d) depth += d * slots_bytes <= room ? 1 : 0;
  int at = 0;
#pragma unroll
  for (int r = 0; r < kRings; ++r) {
    Side& s = g.side[side_of(r)];
    s.depth = depth;
    g.ring_at[r] = at;
    if (r < write_rings(g) || r == kSideRings) at += s.depth * s.slot_bytes;
  }
  return g;
}

//: @region end
//: A SLOT'S TWO EDGES in the barriers' tile: its full edge (its copies landed), then its empty edge (its consumers' releases)
__device__ __forceinline__ SmemAddr full_edge(std::uint64_t* bars, int ring, int slot) {
  return ops::smem_addr(bars + (ring * kMostDepth + slot) * 2);
}

__device__ __forceinline__ SmemAddr empty_edge(std::uint64_t* bars, int ring, int slot) {
  return ops::smem_addr(bars + (ring * kMostDepth + slot) * 2 + 1);
}

//: A SLOT'S POSTED EDGE: its job written, the helper's to take
__device__ __forceinline__ SmemAddr posted_edge(std::uint64_t* bars, int ring, int slot) {
  return ops::smem_addr(bars + kRings * kMostDepth * 2 + ring * kMostDepth + slot);
}

//: THE WARPS THAT RELEASE A RING'S SLOT: both folds' where a tile is both warpgroups', else its one consumer's (a warp of the consumer arrives, every lane)
__device__ __forceinline__ int releasers(const Geometry& g, int ring) {
  return ring < kSideRings && g.split ? kSideRings : 1;
}

//: A RING'S PLACE IN ITS SLOTS: the slot it closes or takes next, and how many times the ring has gone round (the edges' parity)
struct Place {
  int slot;
  int round;
};

__device__ __forceinline__ Place next(Place p, int depth) {
  const bool wrap = p.slot + 1 == depth;
  return {wrap ? 0 : p.slot + 1, p.round + (wrap ? 1 : 0)};
}

//: @region supply.table
//: A RING'S TILES, ITS TABLE WRITTEN: a lane a tile of the ring's own, in the ring's order -- its side's every tile, or, where the write side's tiles are
//: their half's, the tiles of its half on the level the folds halve -- its row stored (`kRowBytes`). Returns the ring's tiles. Once a call: the
//: divisions that place a tile are here and nowhere in the windows' loop.
template <int SIDE, int LEVELS>
__device__ __forceinline__ int table_ring(const Args& a, const Geometry& g, int ring, int lane,
                                          SmemAddr table) {
  const Side& s = g.side[SIDE];
  const bool halves = SIDE == kPlanWrite && !g.split;
  const int group = SIDE == kPlanRead ? a.read_heads : 1;
  const int count = halves ? s.tiles >> 1 : s.tiles;

#pragma unroll 1
  for (int base = 0; base < count; base += kLanes) {
    const int index = base + lane;
    int tile = index;
    if (halves) {
      //: the ring's tiles are its half's on the level the folds halve: the index's bits below that level's stride, the half, the bits above
      const int span_bits = g.half_stride_bits + g.half_bits;
      const int rest = index & ((1 << span_bits) - 1);
      tile = ((index >> span_bits) << (span_bits + 1))
             + (((rest >> g.half_stride_bits) + (ring << g.half_bits)) << g.half_stride_bits)
             + (rest & ((1 << g.half_stride_bits) - 1));
    }
    if (index >= count) continue;
    const SmemAddr row = table + static_cast<SmemAddr>(index * kRowBytes);
#pragma unroll
    for (int l = 0; l < LEVELS; ++l) {
      const std::int64_t region = a.region[SIDE * kCarryMaxLevels + l];
      const int range = s.first[l] + tile_digit(s, tile, l);
      const std::int64_t ranges = std::int64_t{1} << (a.width_bits[l] - s.tile_bits[l]);
      const std::uint64_t words =
          region < 0
              ? 0u
              : reinterpret_cast<std::uint64_t>(a.workspace + region)
                    + static_cast<std::uint64_t>(
                        (static_cast<std::int64_t>(g.head) * group * ranges + range) * a.words * 4);
      ops::store_shared_u64(row + static_cast<SmemAddr>(l * 8), static_cast<std::uint32_t>(words),
                            static_cast<std::uint32_t>(words >> 32));
      ops::store_shared_u32(row + static_cast<SmemAddr>(kRowBlocks + l * 4),
                            static_cast<std::uint32_t>(range * s.tile[l] / kLineBytes));
    }
    ops::store_shared_u32(row + static_cast<SmemAddr>(kRowTile), static_cast<std::uint32_t>(tile));
  }
  return count;
}

//: A FACT LOADED from a ring's block: a word, and an address
__device__ __forceinline__ std::uint32_t fact(SmemAddr facts, int at) {
  return ops::load_shared_u32(facts + static_cast<SmemAddr>(at));
}

__device__ __forceinline__ std::uint64_t fact_wide(SmemAddr facts, int at) {
  const uint2 v = ops::load_shared_u64(facts + static_cast<SmemAddr>(at));
  return static_cast<std::uint64_t>(v.y) << 32 | v.x;
}

//: A LANE'S WORD of `words`: the one at `index`, selected (no register array is indexed at run time)
template <int N>
__device__ __forceinline__ std::uint32_t lane_field(const std::uint32_t (&words)[N], int index) {
  std::uint32_t v = 0u;
#pragma unroll
  for (int j = 0; j < N; ++j) v = index == j ? words[j] : v;
  return v;
}

//: A RING'S FACTS WRITTEN, once a call, by its supply warp: a lane a word of the block's first line (a level's eight words) and of its second (the
//: call's), two stores, none predicated on its lane
template <int SIDE, int LEVELS, int SHARE>
__device__ __forceinline__ void write_facts(const Args& a, const Geometry& g, SmemAddr facts,
                                            int lane) {
  const Side& s = g.side[SIDE];
  const int group = SIDE == kPlanRead ? a.read_heads : 1;
  const std::int64_t tiles = (a.tokens + kRowTokens - 1) / kRowTokens;
  std::uint32_t mine = 0u;
#pragma unroll
  for (int l = 0; l < LEVELS; ++l) {
    const int blocks = (1 << a.width_bits[l]) / kLineBytes;
    const std::uint32_t tile_bytes = static_cast<std::uint32_t>(blocks * kRowTokens * kLineBytes);
    const std::uint32_t head_bytes = static_cast<std::uint32_t>(tiles) * tile_bytes;
    const std::uint64_t rows = reinterpret_cast<std::uint64_t>(
        a.rows[SIDE][l] + static_cast<std::int64_t>(g.head) * group * head_bytes);
    const std::uint64_t scales =
        reinterpret_cast<std::uint64_t>(a.scales[l] + static_cast<std::int64_t>(g.head) * a.tokens);
    const std::uint32_t words[fact_at::kLevel / 4] = {
        static_cast<std::uint32_t>(rows),
        static_cast<std::uint32_t>(rows >> 32),
        static_cast<std::uint32_t>(scales),
        static_cast<std::uint32_t>(scales >> 32),
        tile_bytes,
        head_bytes,
        static_cast<std::uint32_t>((a.words * 4) << (a.width_bits[l] - s.tile_bits[l])),
        static_cast<std::uint32_t>(s.tile[l] > kLineBytes ? s.tile[l] / kLineBytes : 1)};
    mine =
        lane / (fact_at::kLevel / 4) == l ? lane_field(words, lane % (fact_at::kLevel / 4)) : mine;
  }
  ops::store_shared_u32(facts + static_cast<SmemAddr>(lane * 4), mine);

  const int held = a.dv - g.slice * SHARE;
  const std::uint32_t stride = static_cast<std::uint32_t>(a.write_heads * a.dv * 2);
  //: the head's batch and its write head: the write heads are no power of two, a division a call
  const std::uint64_t values = reinterpret_cast<std::uint64_t>(
      reinterpret_cast<const std::uint8_t*>(a.values)
      + static_cast<std::int64_t>(g.head / a.write_heads) * a.tokens * stride
      + (static_cast<std::int64_t>(g.head % a.write_heads) * a.dv + g.slice * SHARE) * 2);
  const std::uint32_t call[9] = {
      static_cast<std::uint32_t>(values),
      static_cast<std::uint32_t>(values >> 32),
      stride,
      static_cast<std::uint32_t>((held < SHARE ? held : SHARE) * 2 / kLineBytes),
      static_cast<std::uint32_t>(s.slot_bytes),
      static_cast<std::uint32_t>(s.routing_at),
      static_cast<std::uint32_t>(s.scales_at),
      static_cast<std::uint32_t>(s.index_at),
      static_cast<std::uint32_t>(s.word_at)};
  ops::store_shared_u32(facts + static_cast<SmemAddr>(fact_at::kValues + lane * 4),
                        lane_field(call, lane));
}

//: @region supply.words
//: A UNIT'S RANGE WORDS INTO REGISTERS, a unit a (tile, head) of a window: each lane its token word a masked level (an unmasked level's is all
//: ones), by a global load asked a unit ahead of the unit's list and waited where the list first uses it -- no copy, no landing edge, no wait
template <int SIDE, int LEVELS>
__device__ __forceinline__ void load_words(const Args& a, SmemAddr facts, SmemAddr row,
                                           std::uint32_t window_words, int head, int lane,
                                           std::uint32_t* out) {
#pragma unroll
  for (int l = 0; l < LEVELS; ++l) {
    out[l] = 0xFFFFFFFFu;
    if (a.region[SIDE * kCarryMaxLevels + l] >= 0) {
      const uint2 at = ops::load_shared_u64(row + static_cast<SmemAddr>(l * 8));
      //: a read head's step: the write side has one head
      const std::uint32_t head_words =
          SIDE == kPlanRead
              ? fact(facts + static_cast<SmemAddr>(l * fact_at::kLevel), fact_at::kHeadWords)
              : 0u;
      const std::uint8_t* words = reinterpret_cast<const std::uint8_t*>(
          (static_cast<std::uint64_t>(at.y) << 32 | at.x) + window_words + lane * 4);
      out[l] = ops::load_global_u32(static_cast<const std::uint32_t*>(
          ops::gather_ptr(words, static_cast<std::uint32_t>(head) * head_words)));
    }
  }
}

//: @region supply.list
//: ONE HEAD'S LIST of a (tile, window) from its range words `words` (`load_words`): each lane a token word of the window, the side's levels' words
//: ANDed, a token past the call's last dead; the live tokens compacted into `list` in order, a lane a token of its word at the token's
//: rank, a trip four tokens of the fullest word (docs/specs/kernels/carry-supply.md#list-unit). A reader is `head WINDOW + token`. Returns the count.
template <int SIDE, int LEVELS, int WINDOW, int STAMP>
__device__ __forceinline__ int list_head(const std::uint32_t* words, std::uint32_t in_call,
                                         int head, int lane, SmemAddr list, Stamps<STAMP>& stamps,
                                         bool stamped) {
  std::uint32_t live = in_call;
#pragma unroll
  for (int l = 0; l < LEVELS; ++l) live &= words[l];

  const int count = ops::bit_count(live);
  const int before = ops::lane_prefix_incl<kLanes>(count) - count;
  const int most = ops::lane_max(count);
  SmemAddr at = list + static_cast<SmemAddr>(before * 2);
  const std::uint32_t token = static_cast<std::uint32_t>(head * WINDOW + lane * 32);
  step<STAMP>(stamps, sites::kD3, stamped);

  //: @region supply.list.stores
  //: the four formed, each in its own register, then their stores back to back at constant displacements, the place advanced once a trip
  constexpr int kStores = 4;
#pragma unroll 1
  for (int k = 0; k < most; k += kStores) {
    std::uint32_t found[kStores];
#pragma unroll
    for (int j = 0; j < kStores; ++j) {
      found[j] = token + static_cast<std::uint32_t>(ops::first_set(live));
      live &= live - 1u;
    }
#pragma unroll
    for (int j = 0; j < kStores; ++j) {
      ops::store_shared_u16_if(j == 0 ? ops::after_values(at, found[1], found[2], found[3])
                                      : at + static_cast<SmemAddr>(j * 2),
                               found[j], k + j < count);
    }
    at += kStores * 2;
  }
  return static_cast<int>(ops::lane_sum(static_cast<std::uint32_t>(count)));
}

//: @region supply.close.values
//: A TRIP OF `ROUNDS` ROUNDS OF THE VALUE LINES from round `r`: the rounds' tokens read, their sources formed, each in its own registers, before the
//: first copy of each four (no copy's source is rewritten behind it), then their copies back to back
template <int ROUNDS, int SHARE>
__device__ __forceinline__ void copy_values(const std::uint8_t* base, std::uint32_t stride,
                                            SmemAddr from, SmemAddr even, SmemAddr odd, int r,
                                            int first, int count, bool mine) {
  constexpr int kPer = kLanes / (SHARE * 2 / kLineBytes);
  std::uint32_t token[ROUNDS];
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) {
    token[j] = ops::load_shared_u16(from + static_cast<SmemAddr>((r + j) * kPer * 2));
  }
  const void* source[ROUNDS];
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) source[j] = ops::gather_wide_here(base, token[j], stride);
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) {
    const SmemAddr to =
        (j % 2 != 0 ? odd : even) + static_cast<SmemAddr>((r + j) * kPer * SHARE * 2);
    const int last = ROUNDS - 1;
    const bool leads = j % 4 == 0 && j + 1 <= last;
    ops::stage_tile_if(leads ? ops::after_formed(to, source[j + 1 <= last ? j + 1 : last],
                                                 source[j + 2 <= last ? j + 2 : last],
                                                 source[j + 3 <= last ? j + 3 : last])
                             : to,
                       source[j], mine && (r + j) * kPer + first < count);
  }
}

//: @region supply.close.values
//: A SLOT'S VALUE LINES ISSUED (the write side's): `count` tokens' lines, their indices read at `tokens`, a lane a 16-byte piece
template <int SHARE, int WINDOW>
__device__ __forceinline__ void issue_values(SmemAddr facts, SmemAddr slot, SmemAddr tokens,
                                             int count, std::uint32_t window, int lane) {
  const int stepped = (count + 15) / 16 * 16;
  //: THE VALUE LINES: a round a warp instruction, `32 / pieces` tokens of it, a lane one piece of one of them; a piece past the head's `d_v` is
  //: never copied. A lane's row advances `per` rows a round, so its swizzled piece alternates between two places where `per` is half the pieces
  constexpr int kPieces = SHARE * 2 / kLineBytes, kPer = kLanes / kPieces;
  const int piece = lane % kPieces, first = lane / kPieces;
  const std::uint32_t stride = fact(facts, fact_at::kStride);
  const bool mine = piece < static_cast<int>(fact(facts, fact_at::kCopied));
  const std::uint8_t* base =
      reinterpret_cast<const std::uint8_t*>(fact_wide(facts, fact_at::kValues))
      + static_cast<std::uint64_t>(window) * WINDOW * stride + piece * kLineBytes;
  const SmemAddr even =
      slot
      + static_cast<SmemAddr>(first * SHARE * 2 + ((piece ^ first) & (kPieces - 1)) * kLineBytes);
  const SmemAddr odd =
      slot
      + static_cast<SmemAddr>(first * SHARE * 2
                              + ((piece ^ (first + kPer)) & (kPieces - 1)) * kLineBytes);
  const SmemAddr from = tokens + static_cast<SmemAddr>(first * 2);
  //: the rounds the count needs, eight a trip and then the four and the two that are left: a trip's tokens read, then its copies issued, so
  //: no copy waits on the load before it and no round past the count is issued
  const int rounds = stepped / kPer;
  int r = 0;
#pragma unroll 1
  for (; r + 8 <= rounds; r += 8) {
    copy_values<8, SHARE>(base, stride, from, even, odd, r, first, count, mine);
  }
  if (r + 4 <= rounds) {
    copy_values<4, SHARE>(base, stride, from, even, odd, r, first, count, mine);
    r += 4;
  }
  //: a round is 8 tokens at the 32-channel share, so a step of 16 tokens is two rounds there and four at 64
  if constexpr (kPer == 8) {
    if (r + 2 <= rounds)
      copy_values<2, SHARE>(base, stride, from, even, odd, r, first, count, mine);
  }
}

//: @region supply.close.routing
//: A SLOT'S ROUTING LINES ISSUED: `count` tokens' lines a plane of the tile at `row`, their indices read at `tokens`, a lane a token
template <int SIDE, int LEVELS, int WINDOW>
__device__ __forceinline__ void issue_routing(SmemAddr facts, SmemAddr row, SmemAddr slot,
                                              SmemAddr tokens, int count, std::uint32_t window,
                                              int lane) {
  const int stepped = (count + 15) / 16 * 16;
  //: a lane's two tokens of the slot, read once for every plane
  const std::uint32_t listed[2] = {
      ops::load_shared_u16(tokens + static_cast<SmemAddr>(lane * 2)),
      ops::load_shared_u16(tokens + static_cast<SmemAddr>((kLanes + lane) * 2))};
  const bool live[2] = {lane < count, kLanes + lane < count};
  SmemAddr to = slot + fact(facts, fact_at::kRoutingAt) + static_cast<SmemAddr>(lane * kLineBytes);
#pragma unroll
  for (int l = 0; l < LEVELS; ++l) {
    //: THE ROUTING LINES, a plane a 16-digit block under the tile on the level: a token's line is its row tile's, at its place in the tile
    const SmemAddr level = facts + static_cast<SmemAddr>(l * fact_at::kLevel);
    const std::uint32_t block =
        ops::load_shared_u32(row + static_cast<SmemAddr>(kRowBlocks + l * 4));
    const std::uint32_t tile_bytes = fact(level, fact_at::kTileBytes);
    //: a head's rows: the write side lists one head
    const std::uint32_t head_bytes = SIDE == kPlanRead ? fact(level, fact_at::kHeadBytes) : 0u;
    const int under = static_cast<int>(fact(level, fact_at::kUnder));
    const std::uint8_t* base =
        reinterpret_cast<const std::uint8_t*>(fact_wide(level, fact_at::kRows))
        + static_cast<std::uint64_t>(window) * (WINDOW / kRowTokens) * tile_bytes
        + static_cast<std::uint64_t>(block) * (kRowTokens * kLineBytes);
    std::uint32_t at[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const std::uint32_t token = listed[half] % WINDOW;
      at[half] = (listed[half] / WINDOW) * head_bytes + (token / kRowTokens) * tile_bytes
                 + (token % kRowTokens) * kLineBytes;
    }
    //: the two tokens' first lines formed once a level; two planes a trip, their four copies back to back at constant displacements, the sources
    //: and the place advanced once a trip; an odd last plane after the loop. No plane past the level's last is issued: a copy switched off by its
    //: size still zero-fills its place
    const std::uint8_t* from[2] = {static_cast<const std::uint8_t*>(ops::gather_ptr(base, at[0])),
                                   static_cast<const std::uint8_t*>(ops::gather_ptr(base, at[1]))};
    SmemAddr plane = to;
    constexpr int kPlanes = 2;
    int k = 0;
#pragma unroll 1
    for (; k + kPlanes <= under; k += kPlanes) {
#pragma unroll
      for (int j = 0; j < kPlanes; ++j) {
        ops::stage_tile_if(plane + static_cast<SmemAddr>(j * kPlaneBytes),
                           from[0] + j * (kRowTokens * kLineBytes), live[0]);
        if (stepped > kLanes) {
          ops::stage_tile_if(plane + static_cast<SmemAddr>(j * kPlaneBytes + kLanes * kLineBytes),
                             from[1] + j * (kRowTokens * kLineBytes), live[1]);
        }
      }
      from[0] += kPlanes * kRowTokens * kLineBytes;
      from[1] += kPlanes * kRowTokens * kLineBytes;
      plane += static_cast<SmemAddr>(kPlanes * kPlaneBytes);
    }
    if (k < under) {
      ops::stage_tile_if(plane, from[0], live[0]);
      if (stepped > kLanes) {
        ops::stage_tile_if(plane + static_cast<SmemAddr>(kLanes * kLineBytes), from[1], live[1]);
      }
    }
    to += static_cast<SmemAddr>(under * kPlaneBytes);
  }
}

//: @region supply.close
//: ONE SLOT CLOSED: the ring's next slot waited empty (its consumers' releases of the round before), `count` listed tokens' operands issued into it in list
//: order -- the value lines (the write side's: a lane a 16-byte piece, the row's pieces swizzled: piece `p` of row `i` at piece `p ^ (i % pieces)`, the
//: order the step's operand reads a row in), the routing lines (a lane a token), the write side's scales, the read side's reader indices -- its word
//: stored, and the full edge armed on the copies' landing. Nothing waited for.
template <int SIDE, int LEVELS, int SHARE, int WINDOW, int STAMP>
__device__ __forceinline__ void close_slot(SmemAddr facts, int ring, SmemAddr row,
                                           std::uint32_t tile, std::uint32_t window, SmemAddr list,
                                           int count, std::uint32_t flags, Place place, int lane,
                                           std::uint64_t* bars, unsigned char* room, int ring_at,
                                           SmemAddr jobs, Stamps<STAMP>& stamps, bool stamped) {
  const SmemAddr job =
      jobs + static_cast<SmemAddr>((ring * kMostDepth + place.slot) * sizeof(JobCell));
  if (place.round > 0) {
    phase<STAMP>(stamps, sites::kEmpty, stamped);
    ops::mbar_wait_suspended(empty_edge(bars, ring, place.slot), (place.round - 1) & 1);
  }
  step<STAMP>(stamps, sites::kD4, stamped);
  //: THE PLACES WRITTEN are the count's whole steps of 16 tokens: a place past the count in its last step is zero bytes (a step reads all 16), and
  //: a place past that step is not written (no step reads it)
  const int stepped = (count + 15) / 16 * 16;
  const SmemAddr slot = ops::smem_addr(room + ring_at)
                        + static_cast<SmemAddr>(place.slot) * fact(facts, fact_at::kSlotBytes);
  if (count > 0) {
    //: the routing lines are the write side's own; the read side's are the helper's, as the write side's value lines are
    issue_routing<SIDE, LEVELS, WINDOW>(facts, row, slot, list, count, window, lane);
    const std::uint32_t listed[2] = {
        ops::load_shared_u16(list + static_cast<SmemAddr>(lane * 2)),
        ops::load_shared_u16(list + static_cast<SmemAddr>((kLanes + lane) * 2))};
    const bool live[2] = {lane < count, kLanes + lane < count};
    step<STAMP>(stamps, sites::kD6, stamped);
    //: @region supply.close.scales
    const std::uint32_t part = fact(facts, fact_at::kScalesAt),
                        index = fact(facts, fact_at::kIndexAt);
    std::uint64_t scales[LEVELS];
    if constexpr (SIDE == kPlanWrite) {
#pragma unroll
      for (int l = 0; l < LEVELS; ++l) {
        scales[l] = fact_wide(facts + static_cast<SmemAddr>(l * fact_at::kLevel), fact_at::kScales);
      }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int i = half * kLanes + lane;
      if (half * kLanes >= stepped) break;
      if constexpr (SIDE == kPlanWrite) {
//: THE WRITE SIDE'S SCALES a level, a lane a token
#pragma unroll
        for (int l = 0; l < LEVELS; ++l) {
          ops::stage_run_if<4>(slot + part + static_cast<SmemAddr>((l * kSlotTokens + i) * 4),
                               ops::gather_ptr(reinterpret_cast<const float*>(scales[l])
                                                   + static_cast<std::uint64_t>(window) * WINDOW,
                                               listed[half] * 4u),
                               live[half]);
        }
      }
      //: THE TOKENS' INDICES, 2 bytes a token: the readout's readers, and what the helper reads a slot's tokens from
      ops::store_shared_u16(slot + index + static_cast<SmemAddr>(i * 2),
                            static_cast<std::uint16_t>(live[half] ? listed[half] : 0u));
    }
  }
  step<STAMP>(stamps, sites::kD7, stamped);
  //: @region supply.close.word
  const SmemAddr word = slot + fact(facts, fact_at::kWordAt);
  //: a lane a field, one store a line: no store is predicated on its lane (a predicated store is a branch and a join a slot)
  const std::uint32_t counted = static_cast<std::uint32_t>(count);
  ops::store_shared_u32(word + static_cast<SmemAddr>(lane * 4), lane == 0   ? counted
                                                                : lane == 1 ? tile
                                                                : lane == 2 ? flags
                                                                            : 0u);
  //: THE SLOT'S JOB, the helper's: the slot, its tile's row, its count, its window and its flags, posted behind the indices
  ops::store_shared_u32(job + static_cast<SmemAddr>(lane * 4),
                        lane == 0   ? static_cast<std::uint32_t>(slot)
                        : lane == 1 ? static_cast<std::uint32_t>(row)
                        : lane == 2 ? counted
                        : lane == 3 ? window
                        : lane == 4 ? flags
                                    : 0u);
  ops::publish_fence();
  ops::mbar_arrive(posted_edge(bars, ring, place.slot));
  phase<STAMP>(stamps, sites::kClose, stamped);
  ops::mbar_arrive_landed(full_edge(bars, ring, place.slot));
  phase<STAMP>(stamps, sites::kRest, stamped);
}

//: @region supply.loop
//: A SUPPLY WARP: ring `ring`'s tiles of every window, in order. A tile with no live token in a window closes no slot; the tile after the one being closed is
//: listed first (the next list beside this one), so a window's last slot of the ring says it ends the window, and a window in which the ring has no live
//: token ends in one empty slot. The warp runs ahead of its consumers as far as the ring's free slots let it, across windows.
template <int SIDE, int LEVELS, int SHARE, int WINDOW, int STAMP>
__device__ __forceinline__ void supply_ring(const Args& a, const Geometry& g, int ring, int lane,
                                            const Shared& shared, unsigned char* room,
                                            Stamps<STAMP>& stamps) {
  std::uint64_t* const bars = shared.bars;
  const SmemAddr table = shared.tables + static_cast<SmemAddr>(ring * kRingTiles * kRowBytes);
  const int tiles = table_ring<SIDE, LEVELS>(a, g, ring, lane, table);
  const SmemAddr facts = shared.facts + static_cast<SmemAddr>(ring * sizeof(FactBlock));
  write_facts<SIDE, LEVELS, SHARE>(a, g, facts, lane);
  ops::publish_fence();
  ops::warp_sync();
  const int depth = g.side[SIDE].depth;
  const SmemAddr lists = shared.lists + static_cast<SmemAddr>(ring * sizeof(ListBuffer<WINDOW>));
  const int ring_at = ring == 0   ? g.ring_at[0]
                      : ring == 1 ? g.ring_at[1]
                                  : g.ring_at[2],
            windows = a.windows;
  const std::int64_t tokens = a.tokens;
  Place place{0, 0};
  //: THE RANGE WORDS run a unit ahead: the unit's now, the next unit's asked while this one is listed and its slots closed
  std::uint32_t words[LEVELS], ahead[LEVELS];
  const int group = SIDE == kPlanRead ? a.read_heads : 1;
  if (tiles > 0 && windows > 0) load_words<SIDE, LEVELS>(a, facts, table, 0u, 0, lane, ahead);

#pragma unroll 1
  for (int window = 0; window < windows; ++window) {
    const std::int64_t left = tokens - (static_cast<std::int64_t>(window) * WINDOW + lane * 32);
    const std::uint32_t in_call = static_cast<std::uint32_t>(ops::opaque(static_cast<int>(
        left >= 32 ? 0xFFFFFFFFu : (left > 0 ? (1u << static_cast<int>(left)) - 1u : 0u))));
    const bool stamped = stamped_window(window, windows);
    phase<STAMP>(stamps, sites::kRest, !stamped && stamped_window(window - 1, windows));
    //: THE HELD TILE and its listed tokens not yet in a slot, at the list buffer's front: at most a slot's, kept until the window's next live tile is
    //: known or the window ends, so the tile's last slot can say which
    int held = -1, pending = 0;

#pragma unroll 1
    for (int k = 0; k < tiles; ++k) {
      phase<STAMP>(stamps, sites::kList, stamped);
      //: ONE HEAD'S LIST AT A TIME, behind the held tokens: a slot is cut as soon as more than a slot's tokens are listed, the rest moved to the front
#pragma unroll 1
      for (int head = 0; head < group; ++head) {
#pragma unroll
        for (int l = 0; l < LEVELS; ++l) words[l] = ahead[l];
        //: the unit after this one: the tile's next head, the next tile's first, the next window's first tile's
        const bool same = head + 1 < group, here = same || k + 1 < tiles;
        const int next_k = same ? k : (k + 1 < tiles ? k + 1 : 0),
                  next_window = here ? window : window + 1;
        if (next_window < windows) {
          load_words<SIDE, LEVELS>(a, facts, table + static_cast<SmemAddr>(next_k * kRowBytes),
                                   static_cast<std::uint32_t>(next_window) * (WINDOW / 32) * 4u,
                                   same ? head + 1 : 0, lane, ahead);
        }
        step<STAMP>(stamps, sites::kD1, stamped);
        step<STAMP>(stamps, sites::kD2, stamped);
        const int listed = list_head<SIDE, LEVELS, WINDOW, STAMP>(
            words, in_call, head, lane, lists + static_cast<SmemAddr>(pending * 2), stamps,
            stamped);
        phase<STAMP>(stamps, sites::kList, stamped);
        if (listed == 0) continue;
        int from = 0;
        if (held != k) {
          //: a new live tile: the held one's last slot is its tile's end and not the window's
          if (held >= 0) {
            const SmemAddr was = table + static_cast<SmemAddr>(held * kRowBytes);
            close_slot<SIDE, LEVELS, SHARE, WINDOW, STAMP>(
                facts, ring, was, ops::load_shared_u32(was + static_cast<SmemAddr>(kRowTile)),
                static_cast<std::uint32_t>(window), lists, pending, kTileEnds, place, lane, bars,
                room, ring_at, shared.jobs, stamps, stamped);
            place = next(place, depth);
            from = pending;
          }
          held = k;
        }
        const SmemAddr row = table + static_cast<SmemAddr>(k * kRowBytes);
        const std::uint32_t tile = ops::load_shared_u32(row + static_cast<SmemAddr>(kRowTile));
        const int end = pending + listed;
#pragma unroll 1
        for (; end - from > kSlotTokens; from += kSlotTokens) {
          close_slot<SIDE, LEVELS, SHARE, WINDOW, STAMP>(
              facts, ring, row, tile, static_cast<std::uint32_t>(window),
              lists + static_cast<SmemAddr>(from * 2), kSlotTokens, 0u, place, lane, bars, room,
              ring_at, shared.jobs, stamps, stamped);
          place = next(place, depth);
        }
        pending = end - from;
        if (from > 0) {
          //: the tokens left, a slot's at most, to the buffer's front: a lane two of them, both read before either is written
          const SmemAddr left_at = lists + static_cast<SmemAddr>(from * 2);
          const std::uint32_t low = ops::load_shared_u16(left_at + static_cast<SmemAddr>(lane * 2));
          const std::uint32_t high =
              ops::load_shared_u16(left_at + static_cast<SmemAddr>((kLanes + lane) * 2));
          ops::store_shared_u16_if(lists + static_cast<SmemAddr>(lane * 2), low, lane < pending);
          ops::store_shared_u16_if(lists + static_cast<SmemAddr>((kLanes + lane) * 2), high,
                                   kLanes + lane < pending);
          ops::publish_fence();
          ops::warp_sync();
        }
      }
    }

    //: THE WINDOW'S END: the held tile's last slot, or one empty slot where no tile had a live token
    const SmemAddr row = table + static_cast<SmemAddr>((held < 0 ? 0 : held) * kRowBytes);
    const std::uint32_t tile =
        held < 0 ? 0u : ops::load_shared_u32(row + static_cast<SmemAddr>(kRowTile));
    close_slot<SIDE, LEVELS, SHARE, WINDOW, STAMP>(
        facts, ring, row, tile, static_cast<std::uint32_t>(window), lists, pending,
        kTileEnds | kWindowEnds, place, lane, bars, room, ring_at, shared.jobs, stamps, stamped);
    place = next(place, depth);
  }
}

//: @region supply.helper
//: THE HELPER, the supply's fourth warp: each slot a ring's warp posts, its shared copies issued -- a fold ring's value lines, the readout ring's
//: routing lines -- and the slot's full edge arrived on their landing; the rings taken in turn as their jobs are posted
template <int LEVELS, int SHARE, int WINDOW, int STAMP>
__device__ __forceinline__ void supply_helper(const Args& a, const Geometry& g, int lane,
                                              const Shared& shared, Stamps<STAMP>& stamps) {
  std::uint64_t* const bars = shared.bars;
  Place place[kRings] = {{0, 0}, {0, 0}, {0, 0}};
  bool done[kRings];
#pragma unroll
  for (int r = 0; r < kRings; ++r) {
    done[r] = a.windows == 0 || !(r < write_rings(g));
  }

#pragma unroll 1
  while (!(done[0] && done[1] && done[2])) {
#pragma unroll
    for (int r = 0; r < kRings; ++r) {
      if (done[r]) continue;
      const bool posted = ops::lane_any(ops::mbar_test(
          posted_edge(bars, r, place[r].slot), static_cast<std::uint32_t>(place[r].round & 1)));
      if (!posted) continue;
      const SmemAddr job =
          shared.jobs + static_cast<SmemAddr>((r * kMostDepth + place[r].slot) * sizeof(JobCell));
      const SmemAddr slot = static_cast<SmemAddr>(ops::load_shared_u32(job));
      const SmemAddr row = static_cast<SmemAddr>(ops::load_shared_u32(job + 4));
      const int count = static_cast<int>(ops::load_shared_u32(job + 8));
      const std::uint32_t window = ops::load_shared_u32(job + 12);
      const std::uint32_t flags = ops::load_shared_u32(job + 16);
      const SmemAddr facts = shared.facts + static_cast<SmemAddr>(r * sizeof(FactBlock));
      const SmemAddr tokens = slot + fact(facts, fact_at::kIndexAt);
      //: a job's copies are its `take`, the wait for the next job its `wait full`
      const bool stamped = stamped_window(static_cast<int>(window), a.windows);
      phase<STAMP>(stamps, sites::kTake, stamped);
      if (count > 0) {
        if (r < kSideRings) {
          issue_values<SHARE, WINDOW>(facts, slot, tokens, count, window, lane);
        } else {
          issue_routing<kPlanRead, LEVELS, WINDOW>(facts, row, slot, tokens, count, window, lane);
        }
      }
      ops::mbar_arrive_landed(full_edge(bars, r, place[r].slot));
      phase<STAMP>(stamps, sites::kFull, stamped);
      place[r] = next(place[r], g.side[side_of(r)].depth);
      done[r] = (flags & kWindowEnds) != 0u && static_cast<int>(window) + 1 == a.windows;
    }
  }
}

//: @region consumers
//: A STUB CONSUMER'S TAKE OF A SLOT: the slot waited full, its word read, the slot copied out where the supply's test records it (`dump`, this consumer the
//: ring's first), and released. Returns the word's flags.
template <int STAMP>
__device__ __forceinline__ std::uint32_t take_slot(const Args& a, const Geometry& g, int ring,
                                                   Place place, bool records, int cta,
                                                   std::int64_t& recorded, int lane,
                                                   std::uint64_t* bars, unsigned char* room,
                                                   Stamps<STAMP>& stamps, bool stamped) {
  //: the ring's side and place, selected: a consumer's ring is the call's, and no register array is indexed at run time
  const bool writes = ring < kSideRings;

  struct {
    int slot_bytes, word_at;
  } s = {writes ? g.side[kPlanWrite].slot_bytes : g.side[kPlanRead].slot_bytes,
         writes ? g.side[kPlanWrite].word_at : g.side[kPlanRead].word_at};

  const int ring_at = ring == 0 ? g.ring_at[0] : ring == 1 ? g.ring_at[1] : g.ring_at[2];
  phase<STAMP>(stamps, sites::kFull, stamped);
  ops::mbar_wait_suspended(full_edge(bars, ring, place.slot), place.round & 1);
  phase<STAMP>(stamps, sites::kTake, stamped);
  const unsigned char* slot = room + ring_at + place.slot * s.slot_bytes;
  const std::uint32_t flags = ops::load_shared_u32(ops::smem_addr(slot + s.word_at + 8));
  if (records && a.dump != nullptr && recorded + s.slot_bytes <= a.dump_bytes) {
    std::uint8_t* to =
        a.dump + (static_cast<std::int64_t>(cta) * kRings + ring) * a.dump_bytes + recorded;
    const int lines = s.slot_bytes / kLineBytes;
#pragma unroll 1
    for (int at = 0; at < lines; at += kLanes) {
      const int line = at + lane < lines ? at + lane : lines - 1;
      ops::copy_shared_to_global_16b(to + line * kLineBytes, slot + line * kLineBytes);
    }
    recorded += s.slot_bytes;
  }
  ops::mbar_arrive(empty_edge(bars, ring, place.slot));
  return flags;
}

//: A STUB CONSUMER of one ring, a window at a time: its slots in turn until one ends the window
template <int STAMP>
__device__ __forceinline__ void stub_consumer(const Args& a, const Geometry& g, int ring,
                                              bool records, int cta, int lane, std::uint64_t* bars,
                                              unsigned char* room, Stamps<STAMP>& stamps) {
  Place place{0, 0};
  std::int64_t recorded = 0;
#pragma unroll 1
  for (int window = 0; window < a.windows; ++window) {
    const bool stamped = stamped_window(window, a.windows);
    phase<STAMP>(stamps, sites::kRest, !stamped && stamped_window(window - 1, a.windows));
    bool ended = false;
#pragma unroll 1
    while (!ended) {
      const std::uint32_t flags = take_slot<STAMP>(a, g, ring, place, records, cta, recorded, lane,
                                                   bars, room, stamps, stamped);
      place = next(place, ring < kSideRings ? g.side[kPlanWrite].depth : g.side[kPlanRead].depth);
      ended = (flags & kWindowEnds) != 0u;
    }
  }
}

//: @region entry
//: THE CARRY'S CTA: the roles' registers split, the room zeroed, the planning launch waited for (the carry launches dependent on it, its prologue before the
//: wait), the plan read and the room laid out, the barriers armed; then each role's body
template <class Bt, int LEVELS, int SHARE, int WINDOW, int STATE, int STAMP>
__global__ __launch_bounds__(kThreads, 1) void carry_cta_kernel(const __grid_constant__ Args a) {
  using Smem = CarrySmem<Bt, LEVELS, SHARE, WINDOW>;
  const int tid = static_cast<int>(threadIdx.x), cta = static_cast<int>(blockIdx.x);
  const int warp = ops::uniform_warp<kThreads / kLanes>(), lane = tid % kLanes;
  Stamps<STAMP> stamps;
  if constexpr (STAMP > 0) {
    stamps = stamp_rows::warp_cursor<kStampCap>(blockIdx, gridDim, blockDim, threadIdx);
    stamps.mark(warpline::id(warpline::kLaunchBegin, 0));
  }
  const Shared shared{Smem::template get<Bars>(), ops::smem_addr(Smem::template get<Facts>()),
                      ops::smem_addr(Smem::template get<Tables>()),
                      ops::smem_addr(Smem::template get<Lists>()),
                      ops::smem_addr(Smem::template get<Jobs>())};
  unsigned char* const room = Smem::template get<Slots>();
  std::uint64_t* const bars = shared.bars;
  const int room_bytes = static_cast<int>(Smem::template kCount<Slots>);
  //: a ring of one slot is served (docs/specs/kernels/carry.md#shared-memory), so every plan fits: its tiles are within these
  static_assert(Smem::template kCount<Slots>
                    >= kSideRings * slot_parts<LEVELS, SHARE>(kPlanWrite, kMostLines<LEVELS>).bytes
                           + slot_parts<LEVELS, SHARE>(kPlanRead, kMostLines<LEVELS>).bytes,
                "a slot a ring fits the slots' tile at the widest tiles");
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
  for (int line = tid; line < room_bytes / kLineBytes; line += kThreads) {
    ops::store_shared_vec16(ops::smem_addr(room + line * kLineBytes), zero);
  }
  ops::dependency_wait();
  const CarryPlan plan = *reinterpret_cast<const CarryPlan*>(a.workspace);
  const Geometry g = geometry_of<LEVELS, SHARE, WINDOW>(a, plan, cta, room_bytes);
  //: a slot's full edge is its supply warp's lanes' copies landed; its empty edge its releasing warps' lanes
  if (tid < kRings * kMostDepth) {
    const int ring = tid / kMostDepth, slot = tid % kMostDepth;
    //: a slot is full on its supply warp's copies and the helper's
    ops::mbar_init(full_edge(bars, ring, slot), kLanes * (ring < kSideRings ? 2 : 1));
    ops::mbar_init(posted_edge(bars, ring, slot), kLanes);
    ops::mbar_init(empty_edge(bars, ring, slot),
                   static_cast<std::uint32_t>(kLanes * releasers(g, ring)));
  }
  ops::publish_fence();
  ops::rendezvous();

  //: THE ROLES, each its registers first and then its body, nothing shared after: the code behind a register count is compiled at it, and
  //: where roles' paths meet again at the least of theirs (docs/guides/registers.md)
  //: a consumer's stub is its warpgroup's first warp
  const bool takes = warp % kGroupWarps == 0;
  if (warp >= kSupplyWarp) {
    //: a supply warp a ring in use: the folds' ring or two, then the readout's
    ops::registers_down<kSupplyRegisters>();
    const int ring = warp - kSupplyWarp;
    if (ring < write_rings(g)) {
      supply_ring<kPlanWrite, LEVELS, SHARE, WINDOW, STAMP>(a, g, ring, lane, shared, room, stamps);
    } else if (ring == kSideRings) {
      supply_ring<kPlanRead, LEVELS, SHARE, WINDOW, STAMP>(a, g, ring, lane, shared, room, stamps);
    } else if (ring > kSideRings) {
      supply_helper<LEVELS, SHARE, WINDOW, STAMP>(a, g, lane, shared, stamps);
    }
  } else if (warp >= kReadWarp) {
    ops::registers_down<kReadRegisters<SHARE>>();
    if (takes) stub_consumer<STAMP>(a, g, kSideRings, true, cta, lane, bars, room, stamps);
  } else {
    ops::registers_up<kFoldRegisters<SHARE>>();
    //: a fold's ring is its own, or the one both read (the first fold the one that records it)
    const int fold = warp / kGroupWarps;
    if (takes) {
      stub_consumer<STAMP>(a, g, g.split ? 0 : fold, !g.split || fold == 0, cta, lane, bars, room,
                           stamps);
    }
  }
  if constexpr (STAMP > 0) {
    stamps.mark(warpline::id(warpline::kLaunchEnd, 0));
    stamps.close();
  }
}

}  // namespace detail
}  // namespace carry
}  // namespace fsla
