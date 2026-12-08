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

//: FIXED by the launch shape (docs/specs/kernels/carry.md#launch-shape): two fold warpgroups, a readout warpgroup and the supply's single-job warps -- a
//: ring's lister, then a ring's copier -- the multiprocessor's whole register file split among the roles
inline constexpr int kLanes = 32, kGroupWarps = 4;
inline constexpr int kFoldWarp = 0, kReadWarp = 2 * kGroupWarps, kListWarp = 3 * kGroupWarps,
                     kCopyWarp = 4 * kGroupWarps, kSecondWarp = 5 * kGroupWarps;
//: a write ring's slot is copied by `kWriteCopiers` warps (its copies dealt among them: `close_slot`'s PART of PARTS), a read ring's by one. The
//: first copier of every ring is at `kCopyWarp + ring`; a write ring's further ones follow at `kSecondWarp`, a ring each, part by part
inline constexpr int kWriteCopiers = 2;
inline constexpr int kThreads = (kSecondWarp + (kWriteCopiers - 1) * 2) * kLanes;

//: FIXED by the ruled rings: the write side's two (the folds'), then the read side's two (the readout's); a ring's supply is a chain of single-job warps
//: joined by rings of shared memory -- its lister hands its copier whole lists through the ring's list entries (docs/specs/kernels/carry-supply.md)
inline constexpr int kRings = 4, kSideRings = 2;

//: FIXED by the lister's look-ahead: a ring's list entries -- the one its copier closes, the one held until the window's next is known, the one being listed
inline constexpr int kListDepth =
    4;  // a power of two: an entry's buffer and round are a mask and a shift
//: a list entry's head before its tokens: its listed count, its tile's table row, its flags (`kWindowEnds`)
inline constexpr int kListHead = 16;

//: FIXED by the step: a slot is 64 listed tokens, four steps of 16 (docs/specs/kernels/carry-supply.md)
inline constexpr int kSlotTokens = 64;

//: FIXED by the barriers' tile: the most slots a ring holds; a ring's depth is what the budget leaves, up to it (docs/specs/kernels/carry.md#ring-depth)
inline constexpr int kMostDepth = 16;

//: FIXED by the bundle (docs/specs/interface/bundle.md): a level's rows are 16-digit blocks, a token's 16 digits a 16-byte line, 64 tokens a tile
inline constexpr int kLineBytes = 16, kRowTokens = 64, kPlaneBytes = kSlotTokens * kLineBytes;

//: A SLOT'S WORD, beside its copies: its listed count, its tile's place among the box's tiles of its side, and its flags
inline constexpr int kWordBytes = 16;
inline constexpr std::uint32_t kTileEnds = 1u, kWindowEnds = 2u;

//: FIXED by the stamps, no card's fact: the entries a warp's row holds beyond warpline's head, and the windows stamped, the call's middle ones (a record
//: of every window is too heavy to store); a mark the row has no room for is counted and not stored (docs/specs/measurement/stamps.md)
inline constexpr std::uint32_t kStampCap = 1020;
inline constexpr int kStampedWindows = 4;

//: A WARP'S STAMPS, by the arm's stamp level (the call's descriptor's `stamp`, docs/specs/measurement/stamps.md): warpline's cursor over its row above
//: none; at none, every distributed arm's, a cursor that stamps nothing, so a phase's mark is the one text at every level
struct Unstamped {
  __device__ void mark(std::uint32_t) const {}
};

template <int STAMP>
using Stamps = std::conditional_t<(STAMP > 0), warpline::Cursor<kStampCap>, Unstamped>;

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
//: EXPERIMENT: 704 threads launch at 80 a thread (56,320); the roles sum to 55,296
inline constexpr int kFoldRegisters = SHARE == 64 ? 104 : 112;
template <int SHARE>
inline constexpr int kReadRegisters = SHARE == 64 ? 80 : 64;
inline constexpr int kListRegisters = 48,
                     kCopyRegisters = 64;  // EXPERIMENT: a stage its own registers

//: THE CTA'S SHARED MEMORY: the slots' barriers (a full and an empty edge a slot), then the room the plan lays out at run time (`Geometry`)
struct Bars;
struct Room;
template <class Bt>
using CarrySmem = SmemLayout<
    Bt, 1,
    Fixed<Bars, std::uint64_t, kRings * kMostDepth * 2 + kRings * 2 + kRings * kListDepth * 2>,
    Rest<Room, unsigned char>>;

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
  int tiles;
  //: the routing lines a token (a level's 16-digit blocks under the tile, at least one), the slot's parts' offsets and its bytes, the ring's depth
  int lines;
  int routing_at, scales_at, index_at, word_at, slot_bytes, depth;
};

//: THE CTA'S GEOMETRY, every thread's alike: its place in the grid, each side's tiles, and the room's layout
struct Geometry {
  int slice, head, box;
  Side side[kPlanSides];
  //: the write side's rings: a tile of two M blocks or more is both warpgroups' (`split`: the rings by the tile's parity), a tile of one block is its half's
  //: warpgroup's (the rings by the folds' half, on the level the folds' box halves)
  bool split;
  int half_level;
  int list_bytes[kPlanSides];
  int list_at[kRings][kListDepth];
  int table_at[kRings];
  //: a ring's two buffers of staged range words: a (masked level, head)'s 32 token words of a window a 128-byte line, a tile's lines the side's
  //: levels by its heads
  int words_at[kRings];
  int words_bytes[kPlanSides];
  int ring_at[kRings];
  int pieces;
};

//: A RING'S TABLE of its own tiles, a row a tile in the ring's order, written once a call (`table_ring`): a level's range words' address for the CTA's
//: first head of the side (null where the level-side is dense), the tile's first 16-digit block on the level, and the tile's place among the box's
inline constexpr int kRowBytes = 64, kRowBlocks = 32, kRowTile = 48;
//: FIXED by the box: a ring holds at most 32 tiles (a 1,024-leaf box of 16-leaf read tiles, half a ring), a lane a tile when the table is written
inline constexpr int kRingTiles = 32;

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
//: the ring's own places in shared memory (its table, its list entries and an entry's bytes, its staged words and a buffer's bytes, its slots), its tiles
//: and its depth
inline constexpr int kTable = kWordAt + 4, kLists = kTable + 4, kEntryBytes = kLists + 4,
                     kStaged = kEntryBytes + 4;
inline constexpr int kWordsBytes = kStaged + 4, kSlots = kWordsBytes + 4, kTiles = kSlots + 4,
                     kDepth = kTiles + 4;
inline constexpr int kBytes = 256;
}  // namespace fact_at

//: a ring's side: the write side's rings first
__device__ __forceinline__ int side_of(int ring) {
  return ring < kSideRings ? kPlanWrite : kPlanRead;
}

//: A TILE'S DIGIT on a level: its place among the box's tiles on it
__device__ __forceinline__ int tile_digit(const Side& s, int tile, int level) {
  return (tile / s.stride[level]) % s.count[level];
}

//: THE RING OF A SIDE'S TILE (0 or 1 of the side's two)
__device__ __forceinline__ int ring_of(const Geometry& g, int side, int tile) {
  if (side == kPlanRead || g.split) return tile & 1;
  const Side& s = g.side[kPlanWrite];
  return tile_digit(s, tile, g.half_level) >= s.count[g.half_level] / 2 ? 1 : 0;
}

//: @region entry
//: THE GEOMETRY of CTA `cta` from the plan's record: the box by the state's leaf order, each side's tiles, the slots and the rings' depths over `room` bytes
template <int LEVELS, int SHARE, int WINDOW>
__device__ inline Geometry geometry_of(const Args& a, const CarryPlan& plan, int cta, int room) {
  Geometry g{};
  const int heads = a.batch * a.write_heads;
  g.slice = cta / (heads * a.boxes);
  const int in_slice = cta - g.slice * heads * a.boxes;
  g.head = in_slice / a.boxes;
  g.box = in_slice - g.head * a.boxes;
  int start[kCarryMaxLevels] = {};
  int rest = g.box;
  for (int k = LEVELS - 1; k >= 0; --k) {
    const int l = a.order[k];
    const int boxes = (1 << a.width_bits[l]) / plan.box[l];
    start[l] = (rest % boxes) * plan.box[l];
    rest /= boxes;
  }
  g.pieces = SHARE * 2 / kLineBytes;
  g.half_level = 0;
  g.split = false;
  for (int l = 0; l < LEVELS; ++l) {
    if (plan.fold_box[l] != plan.box[l]) {
      g.half_level = l;
      g.split = plan.fold_tile[l] > plan.fold_box[l];
    }
  }
  int slots_bytes = 0;
  for (int side = 0; side < kPlanSides; ++side) {
    Side& s = g.side[side];
    const std::int32_t* tile = side == kPlanWrite ? plan.fold_tile : plan.read_tile;
    s.tiles = 1;
    s.lines = 0;
    for (int l = LEVELS - 1; l >= 0; --l) {
      s.tile[l] = tile[l];
      s.first[l] = start[l] / tile[l];
      s.count[l] = plan.box[l] / tile[l];
      s.stride[l] = s.tiles;
      s.tiles *= s.count[l];
      s.lines += tile[l] > kLineBytes ? tile[l] / kLineBytes : 1;
    }
    const int values = side == kPlanWrite ? kSlotTokens * SHARE * 2 : 0;
    s.routing_at = values;
    s.scales_at = s.routing_at + s.lines * kPlaneBytes;
    s.index_at = s.scales_at + (side == kPlanWrite ? LEVELS * kSlotTokens * 4 : 0);
    s.word_at = s.index_at + (side == kPlanRead ? kSlotTokens * 2 : 0);
    s.slot_bytes = (s.word_at + kWordBytes + 127) / 128 * 128;
    //: a ring's lists: the tile being closed and the next, a listed token 2 bytes
    g.list_bytes[side] = kListHead + (side == kPlanRead ? a.read_heads : 1) * WINDOW * 2;
    slots_bytes += kSideRings * s.slot_bytes;
  }
  //: THE ROOM: the lists, then the rings, each side's two at one depth -- what the room leaves after the image and the lists, shared by the slots' bytes
  const int image = plan::carry_leaf_budget(SHARE) * SHARE * 2;
  //: the rings' facts blocks first, at fixed places (`facts_of`), so a supply warp finds its own with no geometry
  int at = kRings * fact_at::kBytes;
  for (int r = 0; r < kRings; ++r) {
    for (int b = 0; b < kListDepth; ++b) {
      g.list_at[r][b] = at;
      at += g.list_bytes[side_of(r)];
    }
    g.table_at[r] = at;
    at += kRingTiles * kRowBytes;
    g.words_bytes[side_of(r)] =
        LEVELS * (side_of(r) == kPlanRead ? a.read_heads : 1) * (WINDOW / 32) * 4;
    g.words_at[r] = at;
    at += 2 * g.words_bytes[side_of(r)];
  }
  at = (at + 127) / 128 * 128;
  int depth = (room - image - at) / slots_bytes;
  depth = depth < 1 ? 1 : (depth > kMostDepth ? kMostDepth : depth);
  for (int r = 0; r < kRings; ++r) {
    Side& s = g.side[side_of(r)];
    s.depth = depth;
    g.ring_at[r] = at;
    at += depth * s.slot_bytes;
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

//: A RING'S STAGED RANGE WORDS' EDGE, one of its two buffers': the words' copies landed
__device__ __forceinline__ SmemAddr words_edge(std::uint64_t* bars, int ring, int buffer) {
  return ops::smem_addr(bars + kRings * kMostDepth * 2 + ring * 2 + buffer);
}

//: A RING'S LIST ENTRY'S TWO EDGES, one of its `kListDepth` buffers': full (`which` 0: the lister's stores published), then empty (1: the copier's release)
__device__ __forceinline__ SmemAddr list_edge(std::uint64_t* bars, int ring, int buffer,
                                              int which) {
  return ops::smem_addr(bars + kRings * kMostDepth * 2 + kRings * 2
                        + (ring * kListDepth + buffer) * 2 + which);
}

//: THE WARPS THAT RELEASE A RING'S SLOT: both folds' where a tile is both warpgroups', else its one consumer's (a warp of the consumer arrives, every lane)
__device__ __forceinline__ int releasers(const Geometry& g, int ring) {
  return ring < kSideRings && g.split ? 2 : 1;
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
//: A RING'S TILES, ITS TABLE WRITTEN: a lane a tile of the ring's own, in the ring's order -- the tiles of its parity, or, where the write side's tiles are
//: their half's, the tiles of its half on the level the folds halve -- its row stored (`kRowBytes`). Returns the ring's tiles. Once a call: the
//: divisions that place a tile are here and nowhere in the windows' loop.
template <int SIDE, int LEVELS>
__device__ inline int table_ring(const Args& a, const Geometry& g, int ring, int lane,
                                 unsigned char* room) {
  const Side& s = g.side[SIDE];
  const int parity = ring % kSideRings;
  const bool halves = SIDE == kPlanWrite && !g.split;
  const int group = SIDE == kPlanRead ? a.read_heads : 1;
  int count = (s.tiles + 1 - parity) / kSideRings, tile = kSideRings * lane + parity;
  if (halves) {
    const int stride = s.stride[g.half_level], half = s.count[g.half_level] / 2,
              span = stride * half;
    const int rest = lane % span;
    count = s.tiles / kSideRings;
    tile = (lane / span) * (span * 2) + (rest / stride + parity * half) * stride + rest % stride;
  }
  if (lane < count) {
    const SmemAddr row = ops::smem_addr(room + g.table_at[ring] + lane * kRowBytes);
#pragma unroll
    for (int l = 0; l < LEVELS; ++l) {
      const std::int64_t region = a.region[SIDE * kCarryMaxLevels + l];
      const int range = s.first[l] + tile_digit(s, tile, l);
      const std::int64_t ranges = (1 << a.width_bits[l]) / s.tile[l];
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

//: A RING'S FACTS BLOCK, at its fixed place at the room's start
__device__ __forceinline__ SmemAddr facts_of(unsigned char* room, int ring) {
  return ops::smem_addr(room) + static_cast<SmemAddr>(ring * fact_at::kBytes);
}

//: A FACT LOADED from a ring's block: a word, and an address
__device__ __forceinline__ std::uint32_t fact(SmemAddr facts, int at) {
  return ops::load_shared_u32(facts + static_cast<SmemAddr>(at));
}

__device__ __forceinline__ std::uint64_t fact_wide(SmemAddr facts, int at) {
  const uint2 v = ops::load_shared_u64(facts + static_cast<SmemAddr>(at));
  return static_cast<std::uint64_t>(v.y) << 32 | v.x;
}

//: A RING'S FACTS WRITTEN, once a call, by its supply warp's first lane (every lane's are alike)
template <int SIDE, int LEVELS, int SHARE>
__device__ inline void write_facts(const Args& a, const Geometry& g, int ring, int ring_tiles,
                                   unsigned char* room, SmemAddr facts, int lane) {
  const Side& s = g.side[SIDE];
  const bool writes = lane == 0;
  const int group = SIDE == kPlanRead ? a.read_heads : 1;
  const std::int64_t tiles = (a.tokens + kRowTokens - 1) / kRowTokens;
#pragma unroll
  for (int l = 0; l < LEVELS; ++l) {
    const SmemAddr level = facts + static_cast<SmemAddr>(l * fact_at::kLevel);
    const int blocks = (1 << a.width_bits[l]) / kLineBytes;
    const std::uint32_t tile_bytes = static_cast<std::uint32_t>(blocks * kRowTokens * kLineBytes);
    const std::uint32_t head_bytes = static_cast<std::uint32_t>(tiles) * tile_bytes;
    const std::uint64_t rows = reinterpret_cast<std::uint64_t>(
        a.rows[SIDE][l] + static_cast<std::int64_t>(g.head) * group * head_bytes);
    const std::uint64_t scales =
        reinterpret_cast<std::uint64_t>(a.scales[l] + static_cast<std::int64_t>(g.head) * a.tokens);
    ops::store_shared_u64_if(level + fact_at::kRows, static_cast<std::uint32_t>(rows),
                             static_cast<std::uint32_t>(rows >> 32), writes);
    ops::store_shared_u64_if(level + fact_at::kScales, static_cast<std::uint32_t>(scales),
                             static_cast<std::uint32_t>(scales >> 32), writes);
    ops::store_shared_u32_if(level + fact_at::kTileBytes, tile_bytes, writes);
    ops::store_shared_u32_if(level + fact_at::kHeadBytes, head_bytes, writes);
    ops::store_shared_u32_if(
        level + fact_at::kHeadWords,
        static_cast<std::uint32_t>(((1 << a.width_bits[l]) / s.tile[l]) * a.words * 4), writes);
    ops::store_shared_u32_if(
        level + fact_at::kUnder,
        static_cast<std::uint32_t>(s.tile[l] > kLineBytes ? s.tile[l] / kLineBytes : 1), writes);
  }
  const int held = a.dv - g.slice * SHARE;
  const std::uint32_t stride = static_cast<std::uint32_t>(a.write_heads * a.dv * 2);
  const std::uint64_t values = reinterpret_cast<std::uint64_t>(
      reinterpret_cast<const std::uint8_t*>(a.values)
      + static_cast<std::int64_t>(g.head / a.write_heads) * a.tokens * stride
      + (static_cast<std::int64_t>(g.head % a.write_heads) * a.dv + g.slice * SHARE) * 2);
  ops::store_shared_u64_if(facts + fact_at::kValues, static_cast<std::uint32_t>(values),
                           static_cast<std::uint32_t>(values >> 32), writes);
  ops::store_shared_u32_if(facts + fact_at::kStride, stride, writes);
  ops::store_shared_u32_if(
      facts + fact_at::kCopied,
      static_cast<std::uint32_t>((held < SHARE ? held : SHARE) * 2 / kLineBytes), writes);
  ops::store_shared_u32_if(facts + fact_at::kSlotBytes, static_cast<std::uint32_t>(s.slot_bytes),
                           writes);
  ops::store_shared_u32_if(facts + fact_at::kRoutingAt, static_cast<std::uint32_t>(s.routing_at),
                           writes);
  ops::store_shared_u32_if(facts + fact_at::kScalesAt, static_cast<std::uint32_t>(s.scales_at),
                           writes);
  ops::store_shared_u32_if(facts + fact_at::kIndexAt, static_cast<std::uint32_t>(s.index_at),
                           writes);
  ops::store_shared_u32_if(facts + fact_at::kWordAt, static_cast<std::uint32_t>(s.word_at), writes);
  ops::store_shared_u32_if(facts + fact_at::kTable, ops::smem_addr(room + g.table_at[ring]),
                           writes);
  ops::store_shared_u32_if(facts + fact_at::kLists, ops::smem_addr(room + g.list_at[ring][0]),
                           writes);
  ops::store_shared_u32_if(facts + fact_at::kEntryBytes,
                           static_cast<std::uint32_t>(g.list_bytes[SIDE]), writes);
  ops::store_shared_u32_if(facts + fact_at::kStaged, ops::smem_addr(room + g.words_at[ring]),
                           writes);
  ops::store_shared_u32_if(facts + fact_at::kWordsBytes,
                           static_cast<std::uint32_t>(g.words_bytes[SIDE]), writes);
  ops::store_shared_u32_if(facts + fact_at::kSlots, ops::smem_addr(room + g.ring_at[ring]), writes);
  ops::store_shared_u32_if(facts + fact_at::kTiles, static_cast<std::uint32_t>(ring_tiles), writes);
  ops::store_shared_u32_if(facts + fact_at::kDepth, static_cast<std::uint32_t>(s.depth), writes);
}

//: @region supply.words
//: A (TILE, WINDOW)'S RANGE WORDS STAGED: each lane its token word of the window, a copy a masked (level, head) into the buffer's line, and the buffer's
//: edge armed on their landing. Issued a tile ahead of the tile's list, so the list reads shared memory and waits on no load
//: (docs/specs/kernels/carry-supply.md)
template <int SIDE, int LEVELS, int WINDOW>
__device__ __forceinline__ void stage_words(const Args& a, SmemAddr facts, SmemAddr row,
                                            std::uint32_t window_words, int lane, SmemAddr buffer,
                                            SmemAddr edge) {
  const int group = SIDE == kPlanRead ? a.read_heads : 1;
#pragma unroll
  for (int l = 0; l < LEVELS; ++l) {
    if (a.region[SIDE * kCarryMaxLevels + l] >= 0) {
      const uint2 at = ops::load_shared_u64(row + static_cast<SmemAddr>(l * 8));
      //: a read head's step: the write side has one head
      const std::uint32_t head_words =
          SIDE == kPlanRead
              ? fact(facts + static_cast<SmemAddr>(l * fact_at::kLevel), fact_at::kHeadWords)
              : 0u;
      const std::uint8_t* words = reinterpret_cast<const std::uint8_t*>(
          (static_cast<std::uint64_t>(at.y) << 32 | at.x) + window_words + lane * 4);
#pragma unroll 1
      for (int h = 0; h < group; ++h) {
        ops::stage_run<4>(buffer + static_cast<SmemAddr>(((l * group + h) * kLanes + lane) * 4),
                          ops::gather_ptr(words, static_cast<std::uint32_t>(h) * head_words));
      }
    }
  }
  ops::mbar_arrive_landed(edge);
}

//: A (TILE, WINDOW)'S RANGE WORDS INTO REGISTERS (the write side's: one head, a word a masked level a lane; an unmasked level's is all ones): asked a
//: tile ahead of the tile's list, as the staged ones are, with no copy, no landing edge and no wait -- the load is waited where the list first uses it
template <int LEVELS, int WINDOW>
__device__ __forceinline__ void load_words(const Args& a, SmemAddr row, std::uint32_t window_words,
                                           int lane, std::uint32_t* out) {
#pragma unroll
  for (int l = 0; l < LEVELS; ++l) {
    out[l] = 0xFFFFFFFFu;
    if (a.region[kPlanWrite * kCarryMaxLevels + l] >= 0) {
      const uint2 at = ops::load_shared_u64(row + static_cast<SmemAddr>(l * 8));
      out[l] = ops::load_global_u32(reinterpret_cast<const std::uint32_t*>(
          (static_cast<std::uint64_t>(at.y) << 32 | at.x) + window_words + lane * 4));
    }
  }
}

//: @region supply.list
//: A (TILE, WINDOW)'S LIST from its range words (the read side's staged in `buffer`, the write side's in the registers `words`): each lane a token word of the window, the side's masked levels' words ANDed (a dense level-side
//: has none), a token past the call's last dead; the live tokens compacted into `list` in order, a lane storing a token of its word at the token's rank,
//: a trip a token of the fullest word (docs/specs/kernels/carry-supply.md). The read side lists its `read_heads` heads' readers head-major, a reader
//: `g WINDOW + token`. Returns the listed count.
template <int SIDE, int LEVELS, int WINDOW, int STAMP>
__device__ __forceinline__ int list_tile(const Args& a, SmemAddr buffer, const std::uint32_t* words,
                                         std::uint32_t in_call, int lane, SmemAddr list,
                                         Stamps<STAMP>& stamps, bool stamped) {
  const int group = SIDE == kPlanRead ? a.read_heads : 1;
  int listed = 0;
#pragma unroll 1
  for (int h = 0; h < group; ++h) {
    std::uint32_t live = in_call;
#pragma unroll
    for (int l = 0; l < LEVELS; ++l) {
      if constexpr (SIDE == kPlanWrite) {
        live &= words[l];
      } else if (a.region[SIDE * kCarryMaxLevels + l] >= 0) {
        live &= ops::load_shared_u32(
            buffer + static_cast<SmemAddr>(((l * group + h) * kLanes + lane) * 4));
      }
    }
    const int count = ops::bit_count(live);
    const int before = ops::lane_prefix_incl<kLanes>(count) - count;
    const int most = ops::lane_max(count);
    SmemAddr at = list + static_cast<SmemAddr>((listed + before) * 2);
    const std::uint32_t token = static_cast<std::uint32_t>(h * WINDOW + lane * 32);
    step<STAMP>(stamps, sites::kD3, stamped);
    //: @region supply.list.stores
    //: four tokens a trip: the four formed, each in its own register, then their stores back to back at constant displacements, the place advanced
    //: once a trip -- no store's place, token or predicate is rewritten behind it
    constexpr int kStores = 4;
#pragma unroll 1
    for (int k = 0; k < most; k += kStores) {
      //: a lane's store is on while it has a token left: its vector before the token is taken, tested once -- no count compared, no index formed
      std::uint32_t found[kStores], had[kStores];
#pragma unroll
      for (int j = 0; j < kStores; ++j) {
        had[j] = live;
        //: the bit's index kept to five bits: an empty vector's -1 would make a token past 2^31, which `after_values` reads as a carry into the place
        found[j] = token | (static_cast<std::uint32_t>(ops::lowest_set_raw(live)) & 31u);
        live &= live - 1u;
      }
#pragma unroll
      for (int j = 0; j < kStores; ++j) {
        ops::store_shared_u16_if(j == 0 ? ops::after_values(at, found[1], found[2], found[3])
                                        : at + static_cast<SmemAddr>(j * 2),
                                 found[j], had[j] != 0u);
      }
      at += kStores * 2;
    }
    listed += static_cast<int>(ops::lane_sum(static_cast<std::uint32_t>(count)));
  }
  return listed;
}

//: @region supply.close
//: ONE SLOT CLOSED: the ring's next slot waited empty (its consumers' releases of the round before), `count` listed tokens' operands issued into it in list
//: order -- the value lines (the write side's: a lane a 16-byte piece, the row's pieces swizzled: piece `p` of row `i` at piece `p ^ (i % pieces)`, the
//: order the step's operand reads a row in), the routing lines (a lane a token), the write side's scales, the read side's reader indices -- its word
//: stored, and the full edge armed on the copies' landing. Nothing waited for.
//: PART of PARTS: the slot's copies dealt among its ring's PARTS copiers, each arriving its lanes on the slot's full edge; the word is part 0's.
//: THE DEAL IS AN EXPLORATION'S, weighed on the central cell (a slot there: four value trips of four copies, about six routing copies a level, four
//: scales): two parts -- the first value trip and the routing | the other trips and the scales; three -- half the trips | half and the scales | the
//: routing; four -- half the trips | half | a level's routing and the scales | the other level's routing.
template <int SIDE, int LEVELS, int SHARE, int WINDOW, int STAMP, int PART, int PARTS>
__device__ __forceinline__ void close_slot(SmemAddr facts, int ring, SmemAddr row,
                                           std::uint32_t tile, std::uint32_t window, SmemAddr list,
                                           int count, std::uint32_t flags, Place place, int lane,
                                           std::uint64_t* bars, SmemAddr slots,
                                           Stamps<STAMP>& stamps, bool stamped) {
  if (place.round > 0) {
    phase<STAMP>(stamps, sites::kEmpty, stamped);
    ops::mbar_wait_suspended(empty_edge(bars, ring, place.slot), (place.round - 1) & 1);
  }
  step<STAMP>(stamps, sites::kD4, stamped);
  //: THE PLACES WRITTEN are the count's whole steps of 16 tokens: a place past the count in its last step is zero bytes (a step reads all 16), and
  //: a place past that step is not written (no step reads it)
  const int stepped = (count + 15) / 16 * 16;
  const SmemAddr slot =
      slots + static_cast<SmemAddr>(place.slot) * fact(facts, fact_at::kSlotBytes);
  if (count > 0) {
    if constexpr (SIDE == kPlanWrite) {
      //: @region supply.close.values
      //: THE VALUE LINES: a round a warp instruction, `32 / pieces` tokens of it, a lane one piece of one of them; a piece past the head's `d_v` is
      //: never copied. A lane's row advances `per` rows a round, so its swizzled piece alternates between two places where `per` is half the pieces
      constexpr int kPieces = SHARE * 2 / kLineBytes, kPer = kLanes / kPieces;
      const int piece = lane % kPieces, first = lane / kPieces;
      const std::uint32_t stride = fact(facts, fact_at::kStride);
      const bool mine = piece < static_cast<int>(fact(facts, fact_at::kCopied));
      const std::uint8_t* base =
          reinterpret_cast<const std::uint8_t*>(fact_wide(facts, fact_at::kValues))
          + static_cast<std::uint64_t>(window) * WINDOW * stride + piece * kLineBytes;
      const SmemAddr even = slot
                            + static_cast<SmemAddr>(
                                first * SHARE * 2 + ((piece ^ first) & (kPieces - 1)) * kLineBytes);
      const SmemAddr odd =
          slot
          + static_cast<SmemAddr>(first * SHARE * 2
                                  + ((piece ^ (first + kPer)) & (kPieces - 1)) * kLineBytes);
      const SmemAddr from = list + static_cast<SmemAddr>(first * 2);
      //: the rounds the count needs, four a trip: their four tokens read, then their four copies issued, so no copy waits on the load before it
      constexpr int kBatch = 4, kTrips = kSlotTokens / kPer / kBatch;
      //: this part's trips, a run of them
      constexpr int kFrom = PARTS == 1 || PART == 0 ? 0
                            : PART == 1             ? (PARTS == 2 ? 1 : kTrips / 2)
                                                    : 0;
      constexpr int kTo = PARTS == 1  ? kTrips
                          : PART == 0 ? (PARTS == 2 ? 1 : kTrips / 2)
                          : PART == 1 ? kTrips
                                      : 0;
      const int rounds = stepped / kPer < kTo * kBatch ? stepped / kPer : kTo * kBatch;
#pragma unroll 1
      for (int r = kFrom * kBatch; r < rounds; r += kBatch) {
        std::uint32_t token[kBatch];
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
          token[j] = ops::load_shared_u16(from + static_cast<SmemAddr>((r + j) * kPer * 2));
        }
        //: the four sources formed, each in its own registers, before the first copy: no copy's source is rewritten behind it
        const void* source[kBatch];
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
          source[j] = ops::gather_wide_here(base, token[j], stride);
        }
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
          const SmemAddr to =
              (j % 2 != 0 ? odd : even) + static_cast<SmemAddr>((r + j) * kPer * SHARE * 2);
          ops::stage_tile_if(j == 0 ? ops::after_formed(to, source[1], source[2], source[3]) : to,
                             source[j], mine && (r + j) * kPer + first < count);
        }
      }
    }
    step<STAMP>(stamps, sites::kD5, stamped);
    //: @region supply.close.routing
    //: a lane's two tokens of the slot, read once for every plane
    const std::uint32_t listed[2] = {
        ops::load_shared_u16(list + static_cast<SmemAddr>(lane * 2)),
        ops::load_shared_u16(list + static_cast<SmemAddr>((kLanes + lane) * 2))};
    const bool live[2] = {lane < count, kLanes + lane < count};
    SmemAddr to =
        slot + fact(facts, fact_at::kRoutingAt) + static_cast<SmemAddr>(lane * kLineBytes);
#pragma unroll
    for (int l = 0; l < LEVELS; ++l) {
      //: THE ROUTING LINES, a plane a 16-digit block under the tile on the level: a token's line is its row tile's, at its place in the tile
      const SmemAddr level = facts + static_cast<SmemAddr>(l * fact_at::kLevel);
      //: a level another part copies: only its planes' place passed
      if (!(PARTS <= 2 ? PART == 0 : PARTS == 3 ? PART == 2 : PART == 2 + l % 2)) {
        to += static_cast<SmemAddr>(fact(level, fact_at::kUnder) * kPlaneBytes);
        continue;
      }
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
      const std::uint8_t* from[2] = {
          static_cast<const std::uint8_t*>(ops::gather_ptr(base, at[0])),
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
    step<STAMP>(stamps, sites::kD6, stamped);
    //: @region supply.close.scales
    const std::uint32_t part =
        fact(facts, SIDE == kPlanWrite ? fact_at::kScalesAt : fact_at::kIndexAt);
    std::uint64_t scales[LEVELS];
    if constexpr (SIDE == kPlanWrite) {
#pragma unroll
      for (int l = 0; l < LEVELS; ++l) {
        scales[l] = fact_wide(facts + static_cast<SmemAddr>(l * fact_at::kLevel), fact_at::kScales);
      }
    }
    constexpr bool kScales = PARTS == 1 || (PARTS == 4 ? PART == 2 : PART == 1);
#pragma unroll
    for (int half = 0; half < (kScales ? 2 : 0); ++half) {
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
      } else {
        //: THE READERS' INDICES, 2 bytes a reader
        ops::store_shared_u16(slot + part + static_cast<SmemAddr>(i * 2),
                              static_cast<std::uint16_t>(live[half] ? listed[half] : 0u));
      }
    }
  }
  step<STAMP>(stamps, sites::kD7, stamped);
  //: @region supply.close.word
  if constexpr (PART == 0) {
    const SmemAddr word = slot + fact(facts, fact_at::kWordAt);
    ops::store_shared_u32_if(word, static_cast<std::uint32_t>(count), lane == 0);
    ops::store_shared_u32_if(word + 4, tile, lane == 0);
    ops::store_shared_u32_if(word + 8, flags, lane == 0);
    ops::publish_fence();
  }
  phase<STAMP>(stamps, sites::kClose, stamped);
  ops::mbar_arrive_landed(full_edge(bars, ring, place.slot));
  phase<STAMP>(stamps, sites::kRest, stamped);
}

//: @region supply.list.loop
//: A RING'S LISTER: the ring's tiles of every window, in order, each non-empty tile's list an ENTRY of the ring's list ring -- its head (listed, the tile's
//: table row, flags), then its tokens -- armed full for the ring's copier. An entry is armed when the window's next non-empty tile is listed or the window
//: ends, so its flags say whether it ends the window; a window with no live token is one entry of none. The lister runs ahead of the copier as far as
//: the list ring's free entries let it, across windows.
template <int SIDE, int LEVELS, int WINDOW, int STAMP>
__device__ inline void list_ring(const Args& a, SmemAddr facts, int ring, int lane,
                                 std::uint64_t* bars, Stamps<STAMP>& stamps) {
  const int tiles = static_cast<int>(fact(facts, fact_at::kTiles)), windows = a.windows;
  const SmemAddr table = fact(facts, fact_at::kTable), lists = fact(facts, fact_at::kLists);
  const SmemAddr staged = fact(facts, fact_at::kStaged);
  const std::uint32_t entry_bytes = fact(facts, fact_at::kEntryBytes);
  const std::uint32_t words_bytes = fact(facts, fact_at::kWordsBytes);
  const std::int64_t tokens = a.tokens;
  //: THE STAGED WORDS run a tile ahead: tile `n` of the call's (window, tile)s in order is staged into buffer `n % 2` while tile `n - 1` is listed
  int staging = 0, entry = 0;
  //: the write side's words are registers: the tile's now, the next tile's asked ahead
  std::uint32_t words[LEVELS], ahead[LEVELS];
  if (tiles > 0 && windows > 0) {
    if constexpr (SIDE == kPlanWrite) {
      load_words<LEVELS, WINDOW>(a, table, 0u, lane, ahead);
    } else {
      stage_words<SIDE, LEVELS, WINDOW>(a, facts, table, 0u, lane, staged,
                                        words_edge(bars, ring, 0));
    }
  }
#pragma unroll 1
  for (int window = 0; window < windows; ++window) {
    const std::int64_t left = tokens - (static_cast<std::int64_t>(window) * WINDOW + lane * 32);
    const std::uint32_t in_call = static_cast<std::uint32_t>(ops::opaque(static_cast<int>(
        left >= 32 ? 0xFFFFFFFFu : (left > 0 ? (1u << static_cast<int>(left)) - 1u : 0u))));
    const bool stamped = stamped_window(window, windows);
    phase<STAMP>(stamps, sites::kRest, !stamped && stamped_window(window - 1, windows));
    bool held = false;
#pragma unroll 1
    for (int k = 0; k <= tiles; ++k) {
      const bool end = k == tiles;
      if (!end) {
        phase<STAMP>(stamps, sites::kList, stamped);
        //: the tile after this one staged first (the next window's first after a window's last), then this one's words waited landed
        const int next_k = k + 1 < tiles ? k + 1 : 0,
                  next_window = k + 1 < tiles ? window : window + 1;
        const int now = staging & 1, round = staging >> 1;
        ++staging;
        if constexpr (SIDE == kPlanWrite) {
#pragma unroll
          for (int l = 0; l < LEVELS; ++l) words[l] = ahead[l];
          if (next_window < windows) {
            load_words<LEVELS, WINDOW>(a, table + static_cast<SmemAddr>(next_k * kRowBytes),
                                       static_cast<std::uint32_t>(next_window) * (WINDOW / 32) * 4u,
                                       lane, ahead);
          }
          step<STAMP>(stamps, sites::kD1, stamped);
          step<STAMP>(stamps, sites::kD2, stamped);
        } else {
          if (next_window < windows) {
            const int then = staging & 1;
            stage_words<SIDE, LEVELS, WINDOW>(
                a, facts, table + static_cast<SmemAddr>(next_k * kRowBytes),
                static_cast<std::uint32_t>(next_window) * (WINDOW / 32) * 4u, lane,
                staged + static_cast<SmemAddr>(then) * words_bytes, words_edge(bars, ring, then));
          }
          step<STAMP>(stamps, sites::kD1, stamped);
          ops::mbar_wait_suspended(words_edge(bars, ring, now), round & 1);
          step<STAMP>(stamps, sites::kD2, stamped);
        }
        //: the entry this tile lists into: the one after the held one, free once its copier released its last use
        const int at = entry + (held ? 1 : 0);
        const SmemAddr to = lists + static_cast<SmemAddr>(at % kListDepth) * entry_bytes;
        if (at >= kListDepth) {
          ops::mbar_wait_suspended(list_edge(bars, ring, at % kListDepth, 1),
                                   (at / kListDepth - 1) & 1);
        }
        const int listed = list_tile<SIDE, LEVELS, WINDOW, STAMP>(
            a, staged + static_cast<SmemAddr>(now) * words_bytes, words, in_call, lane,
            to + static_cast<SmemAddr>(kListHead), stamps, stamped);
        phase<STAMP>(stamps, sites::kList, stamped);
        if (listed == 0) continue;
        ops::store_shared_u32_if(to, static_cast<std::uint32_t>(listed), lane == 0);
        ops::store_shared_u32_if(to + 4, static_cast<std::uint32_t>(k), lane == 0);
      }
      if (held || end) {
        //: THE HELD ENTRY ARMED, flagged the window's last at its end; a window with no live token arms an entry of none
        const SmemAddr armed = lists + static_cast<SmemAddr>(entry % kListDepth) * entry_bytes;
        if (!held) {
          if (entry >= kListDepth) {
            ops::mbar_wait_suspended(list_edge(bars, ring, entry % kListDepth, 1),
                                     (entry / kListDepth - 1) & 1);
          }
          ops::store_shared_u32_if(armed, 0u, lane == 0);
          ops::store_shared_u32_if(armed + 4, 0u, lane == 0);
        }
        ops::store_shared_u32_if(armed + 8, end ? kWindowEnds : 0u, lane == 0);
        ops::publish_fence();
        ops::mbar_arrive(list_edge(bars, ring, entry % kListDepth, 0));
        ++entry;
      }
      held = !end;
    }
  }
}

//: @region supply.copy.loop
//: A RING'S COPIER: the ring's list entries in order, each waited full, its tile's slots closed -- 64 listed tokens a slot in list order, the last flagged
//: its tile's end and, where the entry ends the window, the window's -- and the entry released. It runs ahead of its consumers as far as the ring's free
//: slots let it.
template <int SIDE, int LEVELS, int SHARE, int WINDOW, int STAMP, int PART, int PARTS>
__device__ inline void copy_ring(const Args& a, SmemAddr facts, int ring, int lane,
                                 std::uint64_t* bars, Stamps<STAMP>& stamps) {
  const SmemAddr table = fact(facts, fact_at::kTable), lists = fact(facts, fact_at::kLists);
  const SmemAddr slots = fact(facts, fact_at::kSlots);
  const std::uint32_t entry_bytes = fact(facts, fact_at::kEntryBytes);
  const int depth = static_cast<int>(fact(facts, fact_at::kDepth)), windows = a.windows;
  Place place{0, 0};
  int entry = 0;
#pragma unroll 1
  for (int window = 0; window < windows; ++window) {
    const bool stamped = stamped_window(window, windows);
    phase<STAMP>(stamps, sites::kRest, !stamped && stamped_window(window - 1, windows));
    bool ends = false;
#pragma unroll 1
    while (!ends) {
      const int buffer = entry % kListDepth;
      phase<STAMP>(stamps, sites::kFull, stamped);
      ops::mbar_wait_suspended(list_edge(bars, ring, buffer, 0), (entry / kListDepth) & 1);
      const SmemAddr from = lists + static_cast<SmemAddr>(buffer) * entry_bytes;
      const int listed = static_cast<int>(ops::load_shared_u32(from));
      const SmemAddr row =
          table + static_cast<SmemAddr>(ops::load_shared_u32(from + 4)) * kRowBytes;
      ends = (ops::load_shared_u32(from + 8) & kWindowEnds) != 0u;
      const std::uint32_t tile =
          listed > 0 ? ops::load_shared_u32(row + static_cast<SmemAddr>(kRowTile)) : 0u;
#pragma unroll 1
      for (int at = 0; at < listed || at == 0; at += kSlotTokens) {
        const bool last = at + kSlotTokens >= listed;
        close_slot<SIDE, LEVELS, SHARE, WINDOW, STAMP, PART, PARTS>(
            facts, ring, row, tile, static_cast<std::uint32_t>(window),
            from + static_cast<SmemAddr>(kListHead + at * 2), last ? listed - at : kSlotTokens,
            last ? kTileEnds | (ends ? kWindowEnds : 0u) : 0u, place, lane, bars, slots, stamps,
            stamped);
        place = next(place, depth);
      }
      ops::mbar_arrive(list_edge(bars, ring, buffer, 1));
      ++entry;
    }
  }
}

//: A WRITE RING'S FURTHER COPIER, part `part` of its `kWriteCopiers`: the part a constant for its body
template <int PART, int LEVELS, int SHARE, int WINDOW, int STAMP>
__device__ inline void further_copier(const Args& a, SmemAddr facts, int ring, int part, int lane,
                                      std::uint64_t* bars, Stamps<STAMP>& stamps) {
  if (part == PART) {
    copy_ring<kPlanWrite, LEVELS, SHARE, WINDOW, STAMP, PART, kWriteCopiers>(a, facts, ring, lane,
                                                                             bars, stamps);
  } else {
    if constexpr (PART + 1 < kWriteCopiers) {
      further_copier<PART + 1, LEVELS, SHARE, WINDOW, STAMP>(a, facts, ring, part, lane, bars,
                                                             stamps);
    }
  }
}

//: @region consumers
//: A STUB CONSUMER'S TAKE OF A SLOT: the slot waited full, its word read, the slot copied out where the supply's test records it (`dump`, this consumer the
//: ring's first), and released. Returns the word's flags.
template <int STAMP>
__device__ inline std::uint32_t take_slot(const Args& a, const Geometry& g, int ring, Place place,
                                          bool records, int cta, std::int64_t& recorded, int lane,
                                          std::uint64_t* bars, unsigned char* room,
                                          Stamps<STAMP>& stamps, bool stamped) {
  const Side& s = g.side[side_of(ring)];
  phase<STAMP>(stamps, sites::kFull, stamped);
  ops::mbar_wait_suspended(full_edge(bars, ring, place.slot), place.round & 1);
  phase<STAMP>(stamps, sites::kTake, stamped);
  const unsigned char* slot = room + g.ring_at[ring] + place.slot * s.slot_bytes;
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

//: A STUB CONSUMER over one or two rings, a window at a time: a slot of each in turn until each has ended the window (a fold whose tiles are its half's takes
//: its own ring alone)
template <int STAMP>
__device__ inline void stub_consumer(const Args& a, const Geometry& g, int first, int rings,
                                     bool records, int cta, int lane, std::uint64_t* bars,
                                     unsigned char* room, Stamps<STAMP>& stamps) {
  Place place[kSideRings] = {{0, 0}, {0, 0}};
  std::int64_t recorded[kSideRings] = {0, 0};
#pragma unroll 1
  for (int window = 0; window < a.windows; ++window) {
    const bool stamped = stamped_window(window, a.windows);
    phase<STAMP>(stamps, sites::kRest, !stamped && stamped_window(window - 1, a.windows));
    bool ended[kSideRings] = {false, rings < kSideRings};
#pragma unroll 1
    while (!(ended[0] && ended[1])) {
#pragma unroll 1
      for (int r = 0; r < rings; ++r) {
        if (ended[r]) continue;
        const int ring = first + r;
        const std::uint32_t flags = take_slot<STAMP>(
            a, g, ring, place[r], records, cta, recorded[r], lane, bars, room, stamps, stamped);
        place[r] = next(place[r], g.side[side_of(ring)].depth);
        ended[r] = (flags & kWindowEnds) != 0u;
      }
    }
  }
}

//: @region entry
//: THE CARRY'S CTA: the roles' registers split, the room zeroed, the planning launch waited for (the carry launches dependent on it, its prologue before the
//: wait), the plan read and the room laid out, the barriers armed; then each role's body
template <class Bt, int LEVELS, int SHARE, int WINDOW, int STATE, int STAMP>
__global__ __launch_bounds__(kThreads, 1) void carry_cta_kernel(const __grid_constant__ Args a) {
  using Smem = CarrySmem<Bt>;
  const int tid = static_cast<int>(threadIdx.x), cta = static_cast<int>(blockIdx.x);
  const int warp = tid / kLanes, lane = tid % kLanes;
  Stamps<STAMP> stamps;
  if constexpr (STAMP > 0) {
    stamps = stamp_rows::warp_cursor<kStampCap>(blockIdx, gridDim, blockDim, threadIdx);
    stamps.mark(warpline::id(warpline::kLaunchBegin, 0));
  }
  unsigned char* room = Smem::template get<Room>();
  std::uint64_t* bars = Smem::template get<Bars>();
  const int room_bytes = static_cast<int>(Smem::template kCount<Room>);
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
  for (int line = tid; line < room_bytes / kLineBytes; line += kThreads) {
    ops::store_shared_vec16(ops::smem_addr(room + line * kLineBytes), zero);
  }
  ops::dependency_wait();
  //: THE PROLOGUE, every role's alike and before the roles' registers split: the code after a split is compiled at the split's count, and where
  //: roles' paths meet again at the least of theirs -- so nothing is shared after it (docs/guides/registers.md)
  const CarryPlan plan = *reinterpret_cast<const CarryPlan*>(a.workspace);
  const Geometry g = geometry_of<LEVELS, SHARE, WINDOW>(a, plan, cta, room_bytes);
  //: a slot's full edge is its copier's lanes' copies landed; its empty edge its releasing warps' lanes
  if (tid < kRings * kMostDepth) {
    const int ring = tid / kMostDepth, slot = tid % kMostDepth;
    ops::mbar_init(full_edge(bars, ring, slot), kLanes * (ring < kSideRings ? kWriteCopiers : 1));
    ops::mbar_init(empty_edge(bars, ring, slot),
                   static_cast<std::uint32_t>(kLanes * releasers(g, ring)));
  }
  if (tid < kRings * 2) ops::mbar_init(words_edge(bars, tid / 2, tid % 2), kLanes);
  //: a list entry's full edge is its lister's lanes, its empty edge its copiers'
  if (tid < kRings * kListDepth * 2) {
    const int ring = tid / (kListDepth * 2), which = tid % 2;
    ops::mbar_init(list_edge(bars, ring, tid / 2 % kListDepth, which),
                   kLanes * (which == 1 && ring < kSideRings ? kWriteCopiers : 1));
  }
  ops::publish_fence();
  ops::rendezvous();
  if (warp == kFoldWarp) {
    //: THE RINGS' TABLES AND FACTS, written once a call by one warp for the supply's
#pragma unroll
    for (int ring = 0; ring < kSideRings; ++ring) {
      write_facts<kPlanWrite, LEVELS, SHARE>(a, g, ring,
                                             table_ring<kPlanWrite, LEVELS>(a, g, ring, lane, room),
                                             room, facts_of(room, ring), lane);
      write_facts<kPlanRead, LEVELS, SHARE>(
          a, g, kSideRings + ring,
          table_ring<kPlanRead, LEVELS>(a, g, kSideRings + ring, lane, room), room,
          facts_of(room, kSideRings + ring), lane);
    }
    ops::publish_fence();
  }
  ops::rendezvous();
  //: THE ROLES, each its registers and then its body, nothing shared between them
  if (warp >= kSecondWarp) {
    ops::registers_down<kCopyRegisters>();
    //: EXPERIMENT (the sub-cores: a warp issues on sub-core `warp % 4`): a ring's lister and its copiers each on a sub-core of their own
    const int ring = (warp - kSecondWarp + (warp - kSecondWarp) / kSideRings + 1) % kSideRings;
    further_copier<1, LEVELS, SHARE, WINDOW, STAMP>(
        a, facts_of(room, ring), ring, (warp - kSecondWarp) / kSideRings + 1, lane, bars, stamps);
  } else if (warp >= kCopyWarp) {
    ops::registers_down<kCopyRegisters>();
    const int ring = (warp - kCopyWarp + 2) % kRings;  // EXPERIMENT: off its lister's sub-core
    if (ring >= kSideRings) {
      copy_ring<kPlanRead, LEVELS, SHARE, WINDOW, STAMP, 0, 1>(a, facts_of(room, ring), ring, lane,
                                                               bars, stamps);
    } else {
      copy_ring<kPlanWrite, LEVELS, SHARE, WINDOW, STAMP, 0, kWriteCopiers>(
          a, facts_of(room, ring), ring, lane, bars, stamps);
    }
  } else if (warp >= kListWarp) {
    ops::registers_down<kListRegisters>();
    const int ring = warp - kListWarp;
    if (ring >= kSideRings) {
      list_ring<kPlanRead, LEVELS, WINDOW, STAMP>(a, facts_of(room, ring), ring, lane, bars,
                                                  stamps);
    } else {
      list_ring<kPlanWrite, LEVELS, WINDOW, STAMP>(a, facts_of(room, ring), ring, lane, bars,
                                                   stamps);
    }
  } else if (warp >= kReadWarp) {
    ops::registers_down<kReadRegisters<SHARE>>();
    if (warp == kReadWarp) {
      stub_consumer<STAMP>(a, g, kSideRings, kSideRings, true, cta, lane, bars, room, stamps);
    }
  } else {
    ops::registers_up<kFoldRegisters<SHARE>>();
    if (warp == kFoldWarp || warp == kFoldWarp + kGroupWarps) {
      const int fold = warp / kGroupWarps;
      if (g.split) {
        stub_consumer<STAMP>(a, g, 0, kSideRings, fold == 0, cta, lane, bars, room, stamps);
      } else {
        stub_consumer<STAMP>(a, g, fold, 1, true, cta, lane, bars, room, stamps);
      }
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
