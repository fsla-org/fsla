// THE CARRY'S CTA -- hand CUDA: one CTA a multiprocessor, a box of one batch-head's leaves for the call. Design of record: docs/specs/kernels/carry.md, its
// supply docs/specs/kernels/carry-supply.md, its tiles docs/specs/kernels/carry-execution-tile.md.
//
// BUILT SO FAR (the rebuild's first stage): THE SKELETON -- the roles and their register split, the shared layout sized from the plan at run time, the rings and
// their barriers -- and THE SUPPLY whole. The folds and the readout are STUBS that take each slot in order and release it at once (they hold no state and add
// nothing), so the supply is measured alone and its slots are checked exactly (csrc/fsla/src/carry/tests/test_carry_supply.py reads what the stubs hand out).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "carry/carry_stamps.cuh"
#include "common/ops.cuh"
#include "common/smem_layout.cuh"
#include "common/state_page.cuh"
#include "common/static_for.cuh"
#include "common/stamp_rows.cuh"
#include "common/structure_switch.cuh"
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
//: FIXED by the step's swizzle (`ops::RowsForm`): a value operand is read in 8-row groups, which a write slot's value lines start on
template <int SHARE>
inline constexpr int kValueGroup = 8 * SHARE * 2;
//: FIXED by the tensor step: its K, the tokens a step takes
inline constexpr int kStepTokens = 16;
//: FIXED by a routing line: its 16 digits' bits
inline constexpr int kLineBits = 4;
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
inline constexpr int kFoldRegisters = 184, kReadRegisters = 80;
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
  //: the digits' unit, `255^-levels` (a digit is 1 / 255 of its row's scale), formed once by the host
  float unit;
  //: the grid: a slice's CTAs are every batch-head's boxes
  int boxes, slices;
  //: THE STATE'S PLANES (a stateful arm's): uint8 [B H_w, N / 16, page bytes], the pages at the stored width `stored` (`d_v` to its 32-channel
  //: group); the box a CTA loads at entry (null: a zero state) and stores at exit (null: none stored)
  const std::uint8_t* state_in;
  std::uint8_t* state_out;
  int stored;
  //: THE OUTPUT'S PLANES the readout adds its sums into: `num` fp32 [B, T, H, d_v], `den` fp32 [B, T, H]
  float* num;
  float* den;
  //: THE STUBS' RECORD (the supply's test alone): where a ring's first consumer copies each slot it takes, `dump_bytes` a (CTA, ring); null in a run
  std::uint8_t* dump;
  std::int64_t dump_bytes;
};

//: A RING'S TABLE of its own tiles, a row a tile in the ring's order, written once a call (`ring_tiles`): a level's range words' address for the CTA's
//: first head of the side (null where the level-side is dense), the tile's first 16-digit block on the level, and the tile's place among the box's
inline constexpr int kRowBytes = 64, kRowBlocks = 32, kRowTile = 48;
//: FIXED by the box: a ring holds at most 64 tiles (a 1,024-leaf box of 16-leaf read tiles)
inline constexpr int kRingTiles = 64;

//: THE LIST'S BATCH: the units -- a (tile, read head) of a window -- a supply warp lists together (docs/specs/kernels/carry-supply.md#list-unit).
//: FIXED by the token list: the most units whose densest lists fit its 64 regions beside a ring's sixteen slots
inline constexpr int kBatch = 2;

constexpr int pow2_at_least(int n) {
  int p = 1;
  while (p < n) p *= 2;
  return p;
}

//: A RING'S TOKEN LIST'S REGIONS, a slot's tokens each. FIXED by what may be listed and not released: a ring's unreleased slots' regions (its depth
//: at most), a tile's held last region and a batch's units' (a window's tokens and a started region each)
template <int WINDOW>
inline constexpr int kListRegions =
    pow2_at_least(kMostDepth + 1 + kBatch * (WINDOW / kSlotTokens + 1));

//: A REGION'S WORD: its count, whether it is its tile's last, its tile's row in the ring's table and its tile's place among the box's
namespace region_word {
inline constexpr std::uint32_t kCount = 0x7Fu, kEnds = 0x80u, kRowMask = 0xFFu;
inline constexpr int kRow = 8, kTile = 16;
}  // namespace region_word

//: THE CTA'S SHARED MEMORY (docs/specs/kernels/carry.md#shared-memory): every tenant but the slots a named tile of a size the arm decides
struct Bars;
struct Tables;
struct Lists;
struct Image;
struct Factors;
struct Blocks;
struct Ones;
struct Places;
struct Leaves;
struct Steps;
struct Readers;
struct Slots;

//: a row of a ring's table
struct alignas(64) TableRow {
  unsigned char bytes[kRowBytes];
};

//: A RING'S TOKEN LIST (docs/specs/kernels/carry-supply.md#token-list): its regions' tokens, 2 bytes each; a word a region; a lane's dead place
template <int WINDOW>
struct alignas(128) TokenList {
  std::uint16_t tokens[kListRegions<WINDOW> * kSlotTokens];
  std::uint32_t regions[kListRegions<WINDOW>];
  std::uint32_t dead[kLanes];
};

//: THE FOLDS' FACTORS (docs/specs/kernels/carry.md#expansion-form): a table a fold warp, and a table of zeros no warp writes
inline constexpr int kFactorTables = 2 * kGroupWarps + 1, kZeroFactors = 2 * kGroupWarps;
inline constexpr int kTableBytes = kSlotTokens * 4;

//: THE FOLDS' BLOCKS' TABLES (docs/specs/kernels/carry.md#fold-graph): a table a fold warp, a row a block of its accumulators
struct alignas(16) BlockRow {
  std::uint32_t at[4];
};

//: FIXED by the fold's 128 accumulators a thread at the narrowest share: the most blocks a fold holds
inline constexpr int kMostBlocks = 8;

//: THE DEN STEP'S B (docs/specs/kernels/carry-readout.md#den): a block of ones in bf16, every line of it the same, so a step reads ones
//: whichever of its lines its operand names. FIXED by the step (64 by 8 by 16): two cores of eight 16-byte lines, and as many again
inline constexpr int kOnesWords = 4 * 8 * kLineBytes / 4;
//: FIXED by bf16: 1.0 is 0x3F80, a pair a word
inline constexpr std::uint32_t kOnePair = 0x3F803F80u;

//: A FOLD WARP'S IMAGE PLACES (docs/specs/kernels/carry.md#image-publish), written once a call: where in the image each block of its
//: accumulators is (its first leaf's bytes from the image's start) and each of its 16 accumulator rows (the row's own bytes, a block's
//: added); a row that is no leaf of its tile has `kDeadRow` and a place of its own past the box's leaves
struct alignas(16) ImagePlaces {
  std::uint32_t block[kMostBlocks];
  std::uint32_t row[16];
};

//: A FOLD WARP'S LEAVES (docs/specs/kernels/carry.md#register-budget), its state's load's and store's alone, written at its head and
//: loaded at its exit so no thread carries them across its slots: each block's first leaf, and each lane's two rows' leaf bits
struct alignas(16) FoldLeaves {
  std::uint32_t block[kMostBlocks];
  std::uint32_t mine[kLanes][2];
};

//: FIXED by a place's bits (an image is under 2^31 bytes): a mark no place has
inline constexpr std::uint32_t kDeadRow = 0x80000000u;
//: THE IMAGE'S LAYOUT (docs/specs/kernels/carry.md#image-layout), the step's unswizzled rows form: a RUN is a readout step's 16 rows; a
//: row's 8-channel piece is a 16-byte line, a piece's 8 rows are 8 lines running, a row's pieces `kPieceStride` apart -- its share's
//: channels' and then ITS DEN'S, the den step's 8 columns -- and rows 8-15 start `kImageHalf` on: a line past rows 0-7's pieces, which
//: with a run's skew of up to 7 lines puts the 8 rows of any of a fold's matrix stores on 8 bank groups. FIXED by the step's
//: descriptor: a piece's 8 rows run, 128 bytes
inline constexpr int kPieceStride = 8 * kLineBytes;
template <int SHARE>
inline constexpr int kValuePieces = SHARE * 2 / kLineBytes;
template <int SHARE>
inline constexpr int kImagePieces = kValuePieces<SHARE> + 1;
template <int SHARE>
inline constexpr int kImageHalf = kImagePieces<SHARE> * kPieceStride + kLineBytes;
//: a run's bytes: its two halves and its skew's room, a whole count of 128 bytes
template <int SHARE>
inline constexpr int kImageRun = (2 * kImagePieces<SHARE> + 1) * kPieceStride;
//: FIXED by the launch shape's accumulators, 2 x 128 x 128 a CTA: its leaves at the share, 16 a run
template <int SHARE>
inline constexpr int kImageBytes = 2 * 128 * 128 / SHARE / 16 * kImageRun<SHARE>;
//: FIXED by the launch shape: a tile under a block's 64 leaves is a box under 128, so the image's runs from the eighth are no leaf's
inline constexpr int kDeadRuns = 8;
//: THE IMAGE'S GUARD, each side of it: a readout step of a tile under 16 digits of its batch level reads rows outside its run (their
//: coefficients zero), at most a half's stride and its lines before the run and two pieces more after it
template <int SHARE>
inline constexpr int kImageGuard = kImageHalf<SHARE> + 2 * kPieceStride;
//: THE READOUT'S PLACES (docs/specs/kernels/carry-readout.md#readout-graph), a readout warp's own copy written once a call: where in the
//: image a K-step's 16 rows start from its tile's first place, in lines, with where its readers' line of the batch level's planes and its
//: combination's factors are (`step`, a row a K-step: one load), a tile's first place less its line's shift, with the low four
//: bits of its first digit a level -- the others' in their order, then the batch level's (`tile`) --, and the tile's SHAPE: a word a
//: level but the batch level (`read_other`), then the shape's own (`read_shape`). FIXED by the box: a 1,024-leaf box of read tiles
//: whose batch level holds 8 digits is 128 K-steps
inline constexpr int kReadSteps = 128;
//: FIXED by a stage: the K-steps a straight block issues, two in flight, before it closes its stage. A chunk loads its K-steps' runs
//: in 16-byte vectors, so the table holds a chunk's entries past its last K-step's, never stepped
inline constexpr int kReadChunk = 4;

struct alignas(16) ReadPlaces {
  std::uint32_t step[kReadSteps + kReadChunk];
  std::uint32_t tile[kRingTiles][2];
  std::uint32_t shape[4];
  //: the warp's ring -- its first slot, a slot's bytes, its word's place, its depth -- and the call's output: its first line (64
  //: bits), its slice and the 8-channel groups of it the head's `d_v` covers (`read_out`)
  std::uint32_t ring[4];
  std::uint32_t out[4];
};

inline constexpr int kReadTileAt = (kReadSteps + kReadChunk) * 4,
                     kReadShapeAt = kReadTileAt + kRingTiles * 8, kReadRingAt = kReadShapeAt + 16,
                     kReadOutAt = kReadRingAt + 16;

//: A LEVEL OF A READ TILE BUT ITS BATCH LEVEL, a word: its digits in a tile less one, its digit's place in a combination of the other
//: levels' digits, and the planes before its own in a slot
namespace read_other {
inline constexpr int kShift = 8, kPlanes = 16;

__device__ __forceinline__ std::uint32_t mask(std::uint32_t w) { return w & 0xFFu; }

__device__ __forceinline__ int shift(std::uint32_t w) {
  return static_cast<int>(w >> kShift & 0xFFu);
}

__device__ __forceinline__ std::uint32_t planes(std::uint32_t w) { return w >> kPlanes; }
}  // namespace read_other

//: A READ TILE'S SHAPE, a word: its batch level's lines' bits (a line 16 digits), its combinations' bits, the planes before its batch
//: level's in a slot, and a line's digits' bits (4, or the batch level's own under 16 digits)
namespace read_shape {
inline constexpr int kCombos = 4, kPlanes = 8, kWidth = 16;

__device__ __forceinline__ int line_bits(std::uint32_t w) { return static_cast<int>(w & 15u); }

__device__ __forceinline__ int combo_bits(std::uint32_t w) {
  return static_cast<int>(w >> kCombos & 15u);
}

__device__ __forceinline__ int planes(std::uint32_t w) {
  return static_cast<int>(w >> kPlanes & 0xFFu);
}

__device__ __forceinline__ int width_bits(std::uint32_t w) {
  return static_cast<int>(w >> kWidth & 15u);
}
}  // namespace read_shape

//: FIXED by the readout warpgroup: one shared places table for all four readout warps
inline constexpr int kReadGroups = 1;
//: A READOUT WARP'S FACTORS: four combinations of the other levels' digits, a combination its 16 readers' as 8 pairs `g`, `g + 8` (a thread
//: loads its pair in one load)
inline constexpr int kReadPassCombos = 4, kComboBytes = 16 * 4, kReadFactors = kReadPassCombos * 16;
//: the regions of a CTA's record (`Args::dump`): a ring's slots each, then the image
inline constexpr int kDumps = kRings + 1;

//: RUN-TIME TILE Slots: TENANTS the rings' slots, a ring after a ring, each slot its value lines, routing planes, scales and word;
//: DECIDED BY the plan's tiles a side (the routing planes a token) and the bytes the fixed tiles leave, which set a slot's size and a ring's depth;
//: NOT COMPILE TIME BECAUSE the plan is made on the device a call, so a slot's size is known only there
template <class Bt, int LEVELS, int SHARE, int WINDOW>
using CarrySmem =
    SmemLayout<Bt, 1, Fixed<Bars, std::uint64_t, kRings * kMostDepth * 3 + 2>,
               Fixed<Tables, TableRow, kRings * kRingTiles>,
               Fixed<Lists, TokenList<WINDOW>, kRings>,
               Fixed<Image, std::uint16_t, (kImageBytes<SHARE> + 2 * kImageGuard<SHARE>) / 2>,
               Fixed<Factors, float, kFactorTables * kSlotTokens>,
               Fixed<Blocks, BlockRow, 2 * kGroupWarps * kMostBlocks>,
               Fixed<Ones, std::uint32_t, kOnesWords>, Fixed<Places, ImagePlaces, 2 * kGroupWarps>,
               Fixed<Leaves, FoldLeaves, 2 * kGroupWarps>, Fixed<Steps, ReadPlaces, kReadGroups>,
               Fixed<Readers, float, kGroupWarps * kReadFactors>, Rest<Slots, unsigned char>>;

//: THE TILES' PLACES, every thread's alike: the fixed tiles' first elements and the slots' tile
struct Shared {
  SmemAddr bars, tables, lists, factors, blocks, ones, places, image, slots;
};

//: A ROLE'S HELD PLACES: each tile's address a value of the role's own registers, formed once behind its register count -- an address left a
//: constant of the CTA's shared window is formed again at every use (the window's base read and added each time)
__device__ __forceinline__ SmemAddr held(SmemAddr at) {
  return static_cast<SmemAddr>(ops::opaque(static_cast<int>(at)));
}

__device__ __forceinline__ Shared held(const Shared& s) {
  return Shared{held(s.bars), held(s.tables), held(s.lists), held(s.factors), held(s.blocks),
                held(s.ones), held(s.places), held(s.image), held(s.slots)};
}

//: a ring's side: the write side's rings first
__device__ __forceinline__ int side_of(int ring) {
  return ring < kSideRings ? kPlanWrite : kPlanRead;
}

//: A SLOT'S PARTS for a side whose tile has `lines` routing planes a token: the write side's value lines, the routing planes, the write side's
//: scales, the word (the slot's count, its tile among the box's, its flags and its tile's place in its ring's order, a word each); whole
//: 128-byte lines, a write slot whole 8-row groups of its values
struct SlotParts {
  int routing_at, scales_at, word_at, bytes;
};

//: a write slot's scales are token-major, a token's place 4, 8 or 16 bytes: FIXED by the widths of the fold's loads
template <int LEVELS>
inline constexpr int kScaleStride = LEVELS == 1   ? 4
                                    : LEVELS == 2 ? 8
                                                  : 16;

template <int LEVELS, int SHARE>
constexpr SlotParts slot_parts(int side, int lines) {
  SlotParts p{};
  p.routing_at = side == kPlanWrite ? kSlotTokens * SHARE * 2 : 0;
  p.scales_at = p.routing_at + lines * kPlaneBytes;
  p.word_at = p.scales_at + (side == kPlanWrite ? kSlotTokens * kScaleStride<LEVELS> : 0);
  const int grain = side == kPlanWrite ? kValueGroup<SHARE> : kSlotGrain;
  p.bytes = (p.word_at + kWordBytes + grain - 1) / grain * grain;
  return p;
}

//: FIXED by the contract's widest level, 256 digits: the most routing planes a tile has, that level whole and a plane each other level
template <int LEVELS>
inline constexpr int kMostLines = 256 / kLineBytes + LEVELS - 1;

//: @region entry
//: THE CALL'S PLACE AND SLOTS for a CTA, scalars alone, every thread's alike: its place in the grid, whether the folds read one ring, each
//: side's slot, the rings' depth and places in the slots' tile. A side's tiles a level are its supply warp's alone (`ring_tiles`).
struct Call {
  int slice, head, box;
  //: the folds read one ring where a fold tile is both warpgroups' (two M blocks or more), else a ring a fold
  bool split;
  SlotParts write, read;
  int depth, ring0_at, ring1_at, ring2_at;
};

//: the write side's rings in use (docs/specs/kernels/carry.md#rings)
__device__ __forceinline__ int write_rings(const Call& c) { return c.split ? 1 : kSideRings; }

//: a ring's place in the slots' tile, selected (the ring is the call's)
__device__ __forceinline__ int ring_place(const Call& c, int ring) {
  return ring == 0 ? c.ring0_at : ring == 1 ? c.ring1_at : c.ring2_at;
}

template <int LEVELS, int SHARE>
__device__ __forceinline__ Call call_of(const Args& a, const CarryPlan& plan, int cta, int room) {
  Call c{};
  //: EVERY EXTENT IS A POWER OF TWO (a level's width, a box's and a tile's extents, the boxes a head), so a place is shifts and masks; a head
  //: has at most two slices (the 64-channel share of a head of at most 128 channels)
  const int heads = a.batch * a.write_heads;
  const int in_grid = cta >> ops::first_set(static_cast<std::uint32_t>(a.boxes));
  c.slice = in_grid >= heads ? 1 : 0;
  c.head = in_grid - c.slice * heads;
  c.box = cta & (a.boxes - 1);

  int write_lines = 0, read_lines = 0;
  static_for<LEVELS>([&](auto l) {
    if (plan.fold_box[l] != plan.box[l]) c.split = plan.fold_tile[l] > plan.fold_box[l];
    write_lines += plan.fold_tile[l] > kLineBytes ? plan.fold_tile[l] / kLineBytes : 1;
    read_lines += plan.read_tile[l] > kLineBytes ? plan.read_tile[l] / kLineBytes : 1;
  });
  c.write = slot_parts<LEVELS, SHARE>(kPlanWrite, write_lines);
  c.read = slot_parts<LEVELS, SHARE>(kPlanRead, read_lines);

  //: THE RINGS IN USE at one depth: the slots the tile holds, up to the barriers' (at least one: the entry's assert), counted, not divided
  const int slots_bytes = write_rings(c) * c.write.bytes + c.read.bytes;
  static_for<kMostDepth>([&](auto d) { c.depth += (d + 1) * slots_bytes <= room ? 1 : 0; });
  c.ring0_at = 0;
  c.ring1_at = c.depth * c.write.bytes;
  c.ring2_at = write_rings(c) * c.depth * c.write.bytes;
  return c;
}

//: an address the warp's: uniform to the compiler and held in no thread's registers
__device__ __forceinline__ SmemAddr warp_held(SmemAddr at) {
  return static_cast<SmemAddr>(ops::warp_uniform(static_cast<int>(at)));
}

//: @region end
//: A SLOT'S TWO EDGES in the barriers' tile: its full edge (its copies landed), then its empty edge (its consumers' releases)
__device__ __forceinline__ SmemAddr full_edge(SmemAddr bars, int ring, int slot) {
  return bars + static_cast<SmemAddr>((ring * kMostDepth + slot) * 2 * sizeof(std::uint64_t));
}

__device__ __forceinline__ SmemAddr empty_edge(SmemAddr bars, int ring, int slot) {
  return bars + static_cast<SmemAddr>(((ring * kMostDepth + slot) * 2 + 1) * sizeof(std::uint64_t));
}

//: THE IMAGE'S TWO EDGES (docs/specs/kernels/carry.md#image-publish): ready, the folds' warps' arrivals behind a window's publish, and
//: read, the readout's behind its last read of a window's image
__device__ __forceinline__ SmemAddr image_ready(SmemAddr bars) {
  return bars + static_cast<SmemAddr>(kRings * kMostDepth * 3 * sizeof(std::uint64_t));
}

__device__ __forceinline__ SmemAddr image_read(SmemAddr bars) {
  return image_ready(bars) + static_cast<SmemAddr>(sizeof(std::uint64_t));
}

//: A SLOT'S POSTED EDGE: its job written, the helper's to take
__device__ __forceinline__ SmemAddr posted_edge(SmemAddr bars, int ring, int slot) {
  return bars
         + static_cast<SmemAddr>((kRings * kMostDepth * 2 + ring * kMostDepth + slot)
                                 * sizeof(std::uint64_t));
}

//: THE WARPS THAT RELEASE A RING'S SLOT: both folds' where a tile is both warpgroups', else its one consumer's (a warp of the consumer arrives, every lane)
__device__ __forceinline__ int releasers(const Call& c, int ring) {
  return ring < kSideRings && c.split ? kSideRings : 1;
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

//: A SLOT'S TOKENS: its region of its ring's token list at `list`, the ring's `taken`-th slot's the `taken`-th region, round the list
template <int WINDOW>
__device__ __forceinline__ SmemAddr slot_tokens(SmemAddr list, int taken) {
  return list + static_cast<SmemAddr>((taken & (kListRegions<WINDOW> - 1)) * (kSlotTokens * 2));
}

//: @region entry
//: A SIDE'S TILES of a CTA's box, from the plan, every extent a shift (each is a power of two): a level's tile bits, the box's first tile on it,
//: the level's stride and digit mask in a tile's index, the tiles' bits; and the level the folds halve -- its stride, its bits less one --
//: with whether a write ring's tiles are its half's. Made the warp's: what derives from them is uniform and held in no thread's registers.
template <int LEVELS>
struct Tiles {
  int tile_bits[LEVELS], first[LEVELS], stride_bits[LEVELS], digits[LEVELS];
  int tiles_bits, half_stride_bits, half_bits;
  bool halves;
};

template <int SIDE, int LEVELS>
__device__ __forceinline__ Tiles<LEVELS> side_tiles(const Args& a, const CarryPlan& plan,
                                                    const Call& c) {
  Tiles<LEVELS> t{};
  int box_bits[LEVELS], level_bits[LEVELS], start[LEVELS];

  static_for<LEVELS>([&](auto l) {
    box_bits[l] = ops::warp_uniform(ops::first_set(static_cast<std::uint32_t>(plan.box[l])));
    level_bits[l] = a.width_bits[l] - box_bits[l];
    start[l] = 0;
  });
  int rest = c.box;
  static_for<LEVELS>([&](auto i) {
    //: the levels from the storage-innermost out; the level at a place is the call's, so its values are selected
    const int l = a.order[LEVELS - 1 - decltype(i)::value];
    int bits = 0, shift = 0;
    static_for<LEVELS>([&](auto j) {
      bits = l == j ? level_bits[j] : bits;
      shift = l == j ? box_bits[j] : shift;
    });
    const int value = (rest & ((1 << bits) - 1)) << shift;
    static_for<LEVELS>([&](auto j) { start[j] = l == j ? value : start[j]; });
    rest >>= bits;
  });
  static_for<LEVELS>([&](auto i) {
    constexpr int l = LEVELS - 1 - decltype(i)::value;
    const int tile = SIDE == kPlanWrite ? plan.fold_tile[l] : plan.read_tile[l];
    t.tile_bits[l] = ops::warp_uniform(ops::first_set(static_cast<std::uint32_t>(tile)));
    t.first[l] = ops::warp_uniform(start[l] >> t.tile_bits[l]);
    t.stride_bits[l] = t.tiles_bits;
    t.digits[l] = (1 << (box_bits[l] - t.tile_bits[l])) - 1;
    t.tiles_bits += box_bits[l] - t.tile_bits[l];
  });
  //: the level the folds halve: the last whose fold box is not the box
  int half_stride_bits = 0, half_bits = 0;
  static_for<LEVELS>([&](auto l) {
    if (plan.fold_box[l] != plan.box[l]) {
      half_stride_bits = t.stride_bits[l];
      half_bits = box_bits[l] - t.tile_bits[l] - 1;
    }
  });
  t.half_stride_bits = ops::warp_uniform(half_stride_bits);
  t.half_bits = ops::warp_uniform(half_bits);
  t.halves = SIDE == kPlanWrite && ops::warp_uniform(c.split ? 1 : 0) == 0;
  return t;
}

//: A RING'S TILE AMONG THE BOX'S, from its place `index` in the ring's order: itself, or, where a write ring's tiles are its half's, the tile of
//: half `ring` on the level the folds halve -- the index's bits below that level's stride, the half, the bits above
template <int LEVELS>
__device__ __forceinline__ int box_tile(const Tiles<LEVELS>& t, int index, int ring) {
  const int span_bits = t.half_stride_bits + t.half_bits;
  const int below = index & ((1 << span_bits) - 1);
  const int halved =
      ((index >> span_bits) << (span_bits + 1))
      + (((below >> t.half_stride_bits) + (ring << t.half_bits)) << t.half_stride_bits)
      + (below & ((1 << t.half_stride_bits) - 1));
  return t.halves ? halved : index;
}

//: @region supply.table
//: A RING'S TILES, ITS TABLE WRITTEN, by its supply warp alone: a lane a tile of the ring's own, in the ring's order -- its side's every tile, or,
//: where the write side's tiles are their half's, the tiles of its half on the level the folds halve -- its row stored (`kRowBytes`). Returns
//: the ring's tiles. Once a call: what places a tile is here and nowhere in the windows' loop.
template <int SIDE, int LEVELS>
__device__ __forceinline__ int ring_tiles(const Args& a, const CarryPlan& plan, const Call& c,
                                          int ring, int lane, SmemAddr table) {
  const int group = SIDE == kPlanRead ? a.read_heads : 1;
  const Tiles<LEVELS> t = side_tiles<SIDE, LEVELS>(a, plan, c);
  const int count = (1 << t.tiles_bits) >> (t.halves ? 1 : 0);

#pragma unroll 1
  for (int base = 0; base < count; base += kLanes) {
    const int index = base + lane;
    const int tile = box_tile(t, index, ring);
    //: a lane past the ring's tiles writes its own row of the table's 64, which nothing reads: no lane leaves the loop's body
    const SmemAddr row = table + static_cast<SmemAddr>(index * kRowBytes);
    static_for<LEVELS>([&](auto l) {
      const std::int64_t region = a.region[SIDE * kCarryMaxLevels + l];
      const int range = t.first[l] + ((tile >> t.stride_bits[l]) & t.digits[l]);
      const std::int64_t ranges = std::int64_t{1} << (a.width_bits[l] - t.tile_bits[l]);
      const std::uint64_t words =
          region < 0
              ? 0u
              : reinterpret_cast<std::uint64_t>(a.workspace + region)
                    + static_cast<std::uint64_t>(
                        (static_cast<std::int64_t>(c.head) * group * ranges + range) * a.words * 4);
      ops::store_shared_u64(row + static_cast<SmemAddr>(l * 8), static_cast<std::uint32_t>(words),
                            static_cast<std::uint32_t>(words >> 32));
      ops::store_shared_u32(row + static_cast<SmemAddr>(kRowBlocks + l * 4),
                            static_cast<std::uint32_t>((range << t.tile_bits[l]) / kLineBytes));
    });
    ops::store_shared_u32(row + static_cast<SmemAddr>(kRowTile), static_cast<std::uint32_t>(tile));
  }
  return count;
}

//: A RING'S SOURCES, held by its supply warp for the call (docs/specs/kernels/carry-supply.md#held-facts): its side's tile's bits a level, packed,
//: and the CTA's batch-head. A level's rows and scales at a window, its sizes, a read head's step and the planes under the tile are FORMED WHERE
//: THEY ARE USED (a slot's close, a batch's words) from these and the call's arguments
struct Sources {
  std::uint32_t tiles;
  int head;
};

namespace source {
//: FIXED by the contract: a level's tile is at most 256 digits, its bits under 16
inline constexpr int kTileBits = 4;

//: a level's tile's bits, read out of the ring's word
__device__ __forceinline__ int tile_bits(std::uint32_t tiles, int l) {
  return static_cast<int>(tiles >> (l * kTileBits)) & ((1 << kTileBits) - 1);
}

//: the planes under a level's tile: a plane a 16-digit block
__device__ __forceinline__ int under(std::uint32_t tiles, int l) {
  const int bits = tile_bits(tiles, l);
  return bits > kLineBits ? 1 << (bits - kLineBits) : 1;
}
}  // namespace source

template <int SIDE, int LEVELS>
__device__ __forceinline__ Sources ring_sources(const CarryPlan& plan, const Call& c) {
  int tiles = 0;
  static_for<LEVELS>([&](auto l) {
    const int tile = SIDE == kPlanWrite ? plan.fold_tile[l] : plan.read_tile[l];
    tiles |= ops::first_set(static_cast<std::uint32_t>(tile))
             << (decltype(l)::value * source::kTileBits);
  });
  return Sources{static_cast<std::uint32_t>(ops::warp_uniform(tiles)), ops::warp_uniform(c.head)};
}

//: A UNIT'S PLACE: its tile's row among the ring's, its read head and its window; the unit after it, the units in the order a ring lists them
struct Unit {
  int k, head, window;
};

__device__ __forceinline__ Unit next(Unit u, int tiles, int group) {
  const bool tile_ends = u.head + 1 == group;
  const bool window_ends = tile_ends & (u.k + 1 == tiles);
  return {window_ends ? 0 : u.k + (tile_ends ? 1 : 0), tile_ends ? 0 : u.head + 1,
          u.window + (window_ends ? 1 : 0)};
}

//: @region supply.words
//: A UNIT'S RANGE WORDS INTO REGISTERS: each lane its token word a masked level (an unmasked level's is all ones), by a global load asked a batch
//: ahead of the unit's list. A unit past the call's last window reads the last window's words, never used.
template <int SIDE, int LEVELS, int WINDOW>
__device__ __forceinline__ void load_words(const Args& a, const Sources& s, SmemAddr table, Unit u,
                                           int windows, int lane, std::uint32_t (&out)[LEVELS]) {
  const SmemAddr row = table + static_cast<SmemAddr>(u.k * kRowBytes);
  const std::uint32_t window_words =
      static_cast<std::uint32_t>(u.window < windows ? u.window : windows - 1) * (WINDOW / 32 * 4u);
#pragma unroll
  for (int l = 0; l < LEVELS; ++l) {
    out[l] = 0xFFFFFFFFu;
    if (a.region[SIDE * kCarryMaxLevels + l] >= 0) {
      const uint2 at = ops::load_shared_u64(row + static_cast<SmemAddr>(l * 8));
      const std::uint8_t* words = reinterpret_cast<const std::uint8_t*>(
          (static_cast<std::uint64_t>(at.y) << 32 | at.x) + window_words + lane * 4);
      //: a read head's step, its tile's range words: the write side has one head
      const std::uint32_t step = SIDE == kPlanRead
                                     ? static_cast<std::uint32_t>(u.head)
                                           * (static_cast<std::uint32_t>(a.words * 4)
                                              << (a.width_bits[l] - source::tile_bits(s.tiles, l)))
                                     : 0u;
      out[l] =
          ops::load_global_u32(static_cast<const std::uint32_t*>(ops::gather_ptr(words, step)));
    }
  }
}

//: @region supply.close.values
//: A SLOT'S VALUE LINES ISSUED (the write side's): `count` tokens' lines from the window's values at `base` (the lane's piece), a lane a 16-byte piece.
//: A round is a warp instruction, `32 / pieces` tokens of it; a lane's row advances `per` rows a round, so its swizzled piece alternates between two
//: places where `per` is half the pieces. Every round's token is read and its source formed first; then the copies, a trip of eight rounds a straight
//: block at constant places, a later trip issued where the count reaches it. A round past the count is switched off by its size and zero-fills
//: its rows; a piece past the head's `d_v` likewise. A round's test is against the slot's count less its place, nothing of it the call's to hold.
template <int SHARE>
__device__ __forceinline__ void issue_values(const std::uint8_t* base, std::uint32_t stride,
                                             bool mine, SmemAddr slot, SmemAddr tokens, int count,
                                             int lane) {
  constexpr int kPieces = SHARE * 2 / kLineBytes, kPer = kLanes / kPieces;
  constexpr int kRounds = kSlotTokens / kPer, kTrip = 8;
  const int piece = lane % kPieces, first = lane / kPieces;
  //: a row's turn is its address's bits 7 on (the slot is on an 8-row group): its index at 128-byte rows, half its index at 64
  constexpr int kTurn = 128 / (SHARE * 2);
  const SmemAddr even =
      slot
      + static_cast<SmemAddr>(first * SHARE * 2
                              + ((piece ^ (first / kTurn)) & (kPieces - 1)) * kLineBytes);
  const SmemAddr odd =
      slot
      + static_cast<SmemAddr>(first * SHARE * 2
                              + ((piece ^ ((first + kPer) / kTurn)) & (kPieces - 1)) * kLineBytes);
  const SmemAddr from = tokens + static_cast<SmemAddr>(first * 2);
  std::uint32_t token[kRounds];
#pragma unroll
  for (int r = 0; r < kRounds; ++r) {
    token[r] = ops::load_shared_u16(from + static_cast<SmemAddr>(r * kPer * 2));
  }
  //: every round's source, each in its own registers: no source is formed behind a copy still reading the registers it would take
  const void* source[kRounds];
#pragma unroll
  for (int r = 0; r < kRounds; ++r) source[r] = ops::gather_wide_here(base, token[r], stride);
  static_for<kRounds / kTrip>([&](auto trip) {
    constexpr int kAt = decltype(trip)::value * kTrip;
    if (count > kAt * kPer) {
#pragma unroll
      for (int j = 0; j < kTrip; ++j) {
        const int r = kAt + j;
        const SmemAddr to = (r % 2 != 0 ? odd : even) + static_cast<SmemAddr>(r * kPer * SHARE * 2);
        ops::stage_tile_if(r == 0 ? ops::after_formed(to, source[kRounds - 3], source[kRounds - 2],
                                                      source[kRounds - 1])
                                  : to,
                           source[r], mine && first < count - r * kPer);
      }
    }
  });
}

//: A SUPPLY RING'S CALL- AND WINDOW-INVARIANT ROW AND SCALE BASES, hoisted in uniform registers once a window
template <int SIDE, int LEVELS>
struct RingBases {
  const std::uint8_t* rows[LEVELS];
  std::uint32_t tile_bytes[LEVELS];
  std::uint32_t head_bytes[LEVELS];
  const float* scales[SIDE == kPlanWrite ? LEVELS : 1];
};

//: @region supply.close.routing
//: A SLOT'S ROUTING LINES AND SCALES ISSUED, a lane two of the slot's tokens (`listed`): two levels a trip -- their lines' sources formed, each in
//: its own registers, then their copies back to back, a level's further planes a plane a trip, then (the write side) their scales the same
//: way. A copy of a token past the count is switched off by its size and zero-fills its place.
template <int SIDE, int LEVELS, int WINDOW>
__device__ __forceinline__ void issue_lines(const Sources& sources,
                                            const RingBases<SIDE, LEVELS>& bases, SmemAddr row,
                                            SmemAddr routing, SmemAddr scales,
                                            const std::uint32_t (&listed)[2], int count, int lane) {
  const std::uint32_t tiles =
      static_cast<std::uint32_t>(ops::opaque(static_cast<int>(sources.tiles)));
  constexpr int kPair = 2;
  constexpr SmemAddr kHalf = kLanes * kLineBytes;
  constexpr std::uint32_t kStep = kRowTokens * kLineBytes;
  const bool live[2] = {lane < count, kLanes + lane < count};
  const std::uint32_t token[2] = {listed[0] % WINDOW, listed[1] % WINDOW};
  const std::uint32_t head[2] = {listed[0] / WINDOW, listed[1] / WINDOW};
  SmemAddr to = routing + static_cast<SmemAddr>(lane * kLineBytes);
  const SmemAddr scaled = scales + static_cast<SmemAddr>(lane * kScaleStride<LEVELS>);

  static_for<(LEVELS + 1) / kPair>([&](auto pair) {
    constexpr int kFirst = decltype(pair)::value * kPair;
    constexpr int kLast = kFirst + 1 < LEVELS ? 1 : 0;
    const std::uint8_t* line[kPair][2];
    SmemAddr plane[kPair];
    int under[kPair];
    //: THE LINES' SOURCES, a plane a 16-digit block under the tile on the level: a token's line is its row tile's, at its place in the tile
    static_for<kLast + 1>([&](auto j) {
      constexpr int l = kFirst + decltype(j)::value;
      const std::uint32_t block =
          ops::load_shared_u32(row + static_cast<SmemAddr>(kRowBlocks + l * 4));
      under[j] = source::under(tiles, l);
      const std::uint32_t tile_bytes = bases.tile_bytes[l];
      const std::uint32_t head_bytes = bases.head_bytes[l];
      const std::uint8_t* base =
          static_cast<const std::uint8_t*>(ops::gather_ptr(bases.rows[l], block * kStep));
      static_for<2>([&](auto h) {
        //: a head's rows: the write side lists one head
        const std::uint32_t in_head =
            (token[h] / kRowTokens) * tile_bytes + (token[h] % kRowTokens) * kLineBytes;
        line[j][h] = static_cast<const std::uint8_t*>(
            ops::gather_ptr(base, SIDE == kPlanRead ? head[h] * head_bytes + in_head : in_head));
      });
      plane[j] = to;
      to += static_cast<SmemAddr>(under[j] * kPlaneBytes);
    });
    //: THEIR COPIES back to back, the first ordered after every source of the trip is formed
    const SmemAddr first = ops::after_formed(plane[0], line[0][1], line[kLast][0], line[kLast][1]);
    static_for<kLast + 1>([&](auto j) {
      ops::stage_tile_if(decltype(j)::value == 0 ? first : plane[j], line[j][0], live[0]);
      ops::stage_tile_if(plane[j] + kHalf, line[j][1], live[1]);
    });

    //: A LEVEL'S FURTHER PLANES, where its tile is wider than 16 digits: a plane a trip, no trip where the level has one plane
    static_for<kLast + 1>([&](auto j) {
#pragma unroll 1
      for (int k = 1; k < under[j]; ++k) {
        plane[j] += static_cast<SmemAddr>(kPlaneBytes);
        line[j][0] += kStep;
        line[j][1] += kStep;
        ops::stage_tile_if(plane[j], line[j][0], live[0]);
        ops::stage_tile_if(plane[j] + kHalf, line[j][1], live[1]);
      }
    });

    //: THE WRITE SIDE'S SCALES, behind the lines (no line's source is held across them): the trip's sources formed, then their copies back to back
    if constexpr (SIDE == kPlanWrite) {
      const void* scale[kPair][2];
      static_for<kLast + 1>([&](auto j) {
        constexpr int l = kFirst + decltype(j)::value;
        static_for<2>([&](auto h) {
          scale[j][h] = ops::gather_ptr(bases.scales[l], listed[h] * 4u);
        });
      });
      const SmemAddr lead = ops::after_formed(scaled + static_cast<SmemAddr>(kFirst * 4),
                                              scale[0][1], scale[kLast][0], scale[kLast][1]);
      static_for<kLast + 1>([&](auto j) {
        constexpr int l = kFirst + decltype(j)::value;
        ops::stage_run_if<4>(decltype(j)::value == 0 ? lead : scaled + static_cast<SmemAddr>(l * 4),
                             scale[j][0], live[0]);
        ops::stage_run_if<4>(scaled + static_cast<SmemAddr>(kLanes * kScaleStride<LEVELS> + l * 4),
                             scale[j][1], live[1]);
      });
    }
  });
}

//: @region supply.close
//: ONE SLOT CLOSED (docs/specs/kernels/carry-supply.md): the ring's next slot waited empty, the region at `at` of the ring's token list read -- its
//: word and, a lane two of them, its tokens -- their routing lines and (the write side) scales issued into the slot in list order, the slot's word
//: stored, the slot posted to the value loader (the write side) and its full edge armed on the copies' landing. Nothing waited for but the slot.
template <int SIDE, int LEVELS, int WINDOW, int STAMP>
__device__ __forceinline__ void close_slot(const Sources& sources,
                                           const RingBases<SIDE, LEVELS>& bases, SmemAddr table,
                                           SmemAddr list, std::uint32_t at, bool window_ends,
                                           SmemAddr slot, SmemAddr routing_at, SmemAddr scales_at,
                                           SmemAddr word_at, SmemAddr full, SmemAddr posted,
                                           int round, int lane, Stamps<STAMP>& stamps,
                                           bool stamped) {
  constexpr int kRegions = kListRegions<WINDOW>;
  //: a slot's empty edge follows its full edge; a ring's first round waits the phase before the barrier's first, which is over
  phase<STAMP>(stamps, sites::kEmpty, stamped);
  ops::mbar_wait_suspended(full + static_cast<SmemAddr>(sizeof(std::uint64_t)),
                           static_cast<std::uint32_t>(round + 1) & 1u);
  step<STAMP>(stamps, sites::kD4, stamped);
  const std::uint32_t region = (at / kSlotTokens) & (kRegions - 1);
  const std::uint32_t named = ops::load_shared_u32(
      list + static_cast<SmemAddr>(offsetof(TokenList<WINDOW>, regions) + region * 4));
  const int count = static_cast<int>(named & region_word::kCount);
  const SmemAddr row =
      table
      + static_cast<SmemAddr>(((named >> region_word::kRow) & region_word::kRowMask) * kRowBytes);
  const SmemAddr tokens = list + static_cast<SmemAddr>(region * (kSlotTokens * 2));
  const std::uint32_t listed[2] = {
      ops::load_shared_u16(tokens + static_cast<SmemAddr>(lane * 2)),
      ops::load_shared_u16(tokens + static_cast<SmemAddr>((kLanes + lane) * 2))};
  const SmemAddr word = slot + word_at;
  issue_lines<SIDE, LEVELS, WINDOW>(sources, bases, row, slot + routing_at, slot + scales_at,
                                    listed, count, lane);
  step<STAMP>(stamps, sites::kD6, stamped);
  step<STAMP>(stamps, sites::kD7, stamped);
  //: @region supply.close.word
  //: THE SLOT'S WORD, a lane a field, one store a line: no store is predicated on its lane (a predicated store is a branch and a join a slot)
  const std::uint32_t flags =
      ((named & region_word::kEnds) != 0u ? kTileEnds : 0u) | (window_ends ? kWindowEnds : 0u);
  //: a field a select, none a branch on the lane
  std::uint32_t field = 0u;
  field = lane == 0 ? static_cast<std::uint32_t>(count) : field;
  field = lane == 1 ? named >> region_word::kTile : field;
  field = lane == 2 ? flags : field;
  field = lane == 3 ? (named >> region_word::kRow) & region_word::kRowMask : field;
  ops::store_shared_u32(word + static_cast<SmemAddr>(lane * 4), field);
  ops::publish_fence();
  if constexpr (SIDE == kPlanWrite) ops::mbar_arrive(posted);
  phase<STAMP>(stamps, sites::kClose, stamped);
  ops::mbar_arrive_landed(full);
  phase<STAMP>(stamps, sites::kRest, stamped);
}

//: A RING'S LIST across a window's batches: where its token list ends, and its open tile -- the last with a listed token -- its row, its regions'
//: start and its tokens so far
struct Listed {
  std::uint32_t end, run, tile_tokens;
  int open;
};

//: @region supply.list
//: A BATCH'S UNITS LISTED (docs/specs/kernels/carry-supply.md#list-unit): each unit's levels' words ANDed and its live tokens compacted into the ring's
//: token list in order, behind its tile's tokens so far, and the word of every region they reach written, a lane a region. A reader is
//: `head WINDOW + token`.
template <int LEVELS, int WINDOW, int STAMP>
__device__ __forceinline__ void list_batch(const std::uint32_t (&words)[kBatch][LEVELS],
                                           const Unit (&unit)[kBatch], const bool (&valid)[kBatch],
                                           std::uint32_t in_call, SmemAddr table, SmemAddr list,
                                           SmemAddr dead, int lane, Listed& state,
                                           Stamps<STAMP>& stamps, bool stamped) {
  constexpr int kRegions = kListRegions<WINDOW>;
  constexpr std::uint32_t kListMask = kRegions * kSlotTokens * 2 - 1;
  const SmemAddr regions = list + static_cast<SmemAddr>(offsetof(TokenList<WINDOW>, regions));
  std::uint32_t live[kBatch];
  int count[kBatch], incl[kBatch];
  static_for<kBatch>([&](auto b) {
    std::uint32_t mask = in_call;
#pragma unroll
    for (int l = 0; l < LEVELS; ++l) mask &= words[b][l];
    live[b] = valid[b] ? mask : 0u;
    count[b] = ops::bit_count(live[b]);
    incl[b] = count[b];
  });
  ops::lane_prefix_incl_each<kLanes, kBatch>(incl);
  step<STAMP>(stamps, sites::kD2, stamped);

  //: THE UNITS' TOTALS and their tiles' places, then each unit's place in the list, in turn: a unit with a token whose tile is not the open one
  //: opens it at the next whole region
  std::uint32_t total[kBatch], tile[kBatch];
  int fullest = 0;
  static_for<kBatch>([&](auto b) {
    total[b] = ops::lane_sum(static_cast<std::uint32_t>(count[b]));
    tile[b] = ops::load_shared_u32(table + static_cast<SmemAddr>(unit[b].k * kRowBytes + kRowTile));
    fullest = count[b] > fullest ? count[b] : fullest;
  });
  const int most = ops::lane_max(fullest);
  std::uint32_t place[kBatch], reader[kBatch];
  int left[kBatch];
  static_for<kBatch>([&](auto b) {
    const bool opens = (total[b] > 0u) & (unit[b].k != state.open);
    state.run = opens ? (state.end + kSlotTokens - 1) / kSlotTokens * kSlotTokens : state.run;
    state.tile_tokens = opens ? 0u : state.tile_tokens;
    state.open = opens ? unit[b].k : state.open;
    const std::uint32_t at = state.run + state.tile_tokens;
    //: the tile's last region so far is written again: the unit's tokens may follow it
    const std::uint32_t first =
        ((state.tile_tokens > 0u ? state.tile_tokens : 1u) - 1u) / kSlotTokens;
    state.tile_tokens += total[b];
    state.end = state.run + state.tile_tokens;
    const int in_tile = static_cast<int>(first) + lane;
    const int held = static_cast<int>(state.tile_tokens) - kSlotTokens * in_tile;
    const std::uint32_t named = static_cast<std::uint32_t>(held < kSlotTokens ? held : kSlotTokens)
                                | (held <= kSlotTokens ? region_word::kEnds : 0u)
                                | static_cast<std::uint32_t>(unit[b].k) << region_word::kRow
                                | tile[b] << region_word::kTile;
    const bool reaches = (total[b] > 0u) & (held > 0);
    const std::uint32_t region =
        (state.run / kSlotTokens + static_cast<std::uint32_t>(in_tile)) & (kRegions - 1);
    ops::store_shared_u32(reaches ? regions + static_cast<SmemAddr>(region * 4) : dead, named);
    //: a lane's tokens are taken from its word's top, so its place starts at its last token's and steps down
    place[b] = 2u * (at + static_cast<std::uint32_t>(incl[b]) - 1u);
    left[b] = count[b];
    reader[b] = static_cast<std::uint32_t>(unit[b].head * WINDOW + lane * 32);
  });
  step<STAMP>(stamps, sites::kD3, stamped);

  //: @region supply.list.stores
  //: THE TOKENS' STORES, four of each unit's a trip, a token of every unit before the next token of any: a lane past its count stores to its own dead
  //: place, so no store is predicated (a predicated store is a branch and a join a trip)
  constexpr int kStores = 4;
#pragma unroll 1
  for (int k = 0; k < most; k += kStores) {
    static_for<kStores>([&](auto j) {
      constexpr int n = decltype(j)::value;
      static_for<kBatch>([&](auto b) {
        const int bit = ops::take_highest(live[b]);
        const SmemAddr to =
            left[b] > n ? list + static_cast<SmemAddr>((place[b] - 2u * n) & kListMask) : dead;
        ops::store_shared_u16(to, static_cast<std::uint16_t>(reader[b] + bit));
      });
    });
    static_for<kBatch>([&](auto b) {
      left[b] -= kStores;
      place[b] -= 2u * kStores;
    });
  }
}

//: @region supply.loop
//: A SUPPLY WARP: ring `ring`'s units of every window, a batch at a time, ahead of its consumers as far as the ring's free slots let it -- a batch's
//: units listed, then every slot they make closable closed (docs/specs/kernels/carry-supply.md#token-list).
template <int SIDE, int LEVELS, int SHARE, int WINDOW, int STAMP>
__device__ inline void supply_ring(const Args& a, const CarryPlan& plan, const Call& c, int ring,
                                   int lane, const Shared& shared, Stamps<STAMP>& stamps) {
  constexpr int kRegions = kListRegions<WINDOW>;
  constexpr SmemAddr kEdge = sizeof(std::uint64_t);
  const SmemAddr table = shared.tables + static_cast<SmemAddr>(ring * kRingTiles * kRowBytes);
  const int tiles = ops::warp_uniform(ring_tiles<SIDE, LEVELS>(a, plan, c, ring, lane, table));
  ops::publish_fence();
  ops::warp_sync();
  //: THE RING'S FACTS FOR THE CALL, each held: its sources a level, its slot's parts, its places
  const Sources sources = ring_sources<SIDE, LEVELS>(plan, c);
  const SlotParts& parts = SIDE == kPlanWrite ? c.write : c.read;
  const SmemAddr routing_at = static_cast<SmemAddr>(ops::warp_uniform(parts.routing_at)),
                 scales_at = static_cast<SmemAddr>(ops::warp_uniform(parts.scales_at)),
                 word_at = static_cast<SmemAddr>(ops::warp_uniform(parts.word_at));
  const int slot_bytes = ops::warp_uniform(parts.bytes), depth = ops::warp_uniform(c.depth);
  const SmemAddr slots =
      shared.slots + static_cast<SmemAddr>(ops::warp_uniform(ring_place(c, ring)));
  const SmemAddr list = shared.lists + static_cast<SmemAddr>(ring * sizeof(TokenList<WINDOW>));
  const SmemAddr regions = list + static_cast<SmemAddr>(offsetof(TokenList<WINDOW>, regions));
  const SmemAddr dead = list + static_cast<SmemAddr>(offsetof(TokenList<WINDOW>, dead) + lane * 4);
  const SmemAddr full = full_edge(shared.bars, ring, 0), posted = posted_edge(shared.bars, ring, 0);
  const int group = SIDE == kPlanRead ? ops::warp_uniform(a.read_heads) : 1;
  const int units = tiles * group, windows = ops::warp_uniform(a.windows);
  const std::int64_t tokens = a.tokens;
  RingBases<SIDE, LEVELS> bases{};
  {
    const std::int64_t at_head =
        static_cast<std::int64_t>(ops::warp_uniform(sources.head)) * (SIDE == kPlanRead ? group : 1);
    const std::uint32_t row_tiles =
        static_cast<std::uint32_t>((a.tokens + kRowTokens - 1) / kRowTokens);
    static_for<LEVELS>([&](auto l) {
      constexpr int kL = decltype(l)::value;
      const std::uint32_t tb = static_cast<std::uint32_t>(kRowTokens * kLineBytes)
                               << (a.width_bits[kL] - kLineBits);
      const std::uint32_t hb = row_tiles * tb;
      bases.tile_bytes[kL] = tb;
      bases.head_bytes[kL] = hb;
      bases.rows[kL] = a.rows[SIDE][kL] + at_head * hb;
      if constexpr (SIDE == kPlanWrite) bases.scales[kL] = a.scales[kL] + at_head * a.tokens;
    });
  }

  Place place{0, 0};
  Listed state{0u, 0u, 0u, -1};
  //: the token list's place the ring has closed to, a region a slot
  std::uint32_t closed = 0u;
  //: THE RANGE WORDS run a batch ahead: the batch's now, the next batch's asked while this one is listed and its slots closed
  Unit cursor{0, 0, 0};
  std::uint32_t ahead[kBatch][LEVELS];
  if (windows > 0) {
    Unit u = cursor;
    static_for<kBatch>([&](auto b) {
      load_words<SIDE, LEVELS, WINDOW>(a, sources, table, u, windows, lane, ahead[b]);
      u = next(u, tiles, group);
    });
  }

#pragma unroll 1
  for (int window = 0; window < windows; ++window) {
    //: a call is under 2^31 tokens (its descriptor's), so what is left of it past a window's word is 32 bits
    const int left = static_cast<int>(tokens) - (window * WINDOW + lane * 32);
    const std::uint32_t in_call = static_cast<std::uint32_t>(ops::opaque(static_cast<int>(
        left >= 32 ? 0xFFFFFFFFu : (left > 0 ? (1u << static_cast<int>(left)) - 1u : 0u))));
    const bool stamped = stamped_window(window, windows);
    phase<STAMP>(stamps, sites::kRest, !stamped && stamped_window(window - 1, windows));
    //: no tile is open at a window's start, and its first token starts a region
    state.open = -1;
    state.tile_tokens = 0u;
    state.run = state.end;
    const std::uint32_t window_at = state.end;

#pragma unroll 1
    for (int index = 0; index < units || index == 0; index += kBatch) {
      phase<STAMP>(stamps, sites::kList, stamped);
      Unit unit[kBatch];
      bool valid[kBatch];
      std::uint32_t words[kBatch][LEVELS];
      Unit u = cursor;
      static_for<kBatch>([&](auto b) {
        unit[b] = u;
        valid[b] = index + decltype(b)::value < units;
#pragma unroll
        for (int l = 0; l < LEVELS; ++l) words[b][l] = ahead[b][l];
        u = next(u, tiles, group);
      });
      //: the next batch's units: those after this batch's, or the next window's first (a batch is one window's)
      const bool last = index + kBatch >= units;
      cursor = last ? Unit{0, 0, window + 1} : u;
      u = cursor;
      static_for<kBatch>([&](auto b) {
        load_words<SIDE, LEVELS, WINDOW>(a, sources, table, u, windows, lane, ahead[b]);
        u = next(u, tiles, group);
      });
      step<STAMP>(stamps, sites::kD1, stamped);
      list_batch<LEVELS, WINDOW, STAMP>(words, unit, valid, in_call, table, list, dead, lane, state,
                                        stamps, stamped);
      phase<STAMP>(stamps, sites::kList, stamped);

      //: THE SLOTS NOW CLOSABLE: every region before the open tile's last, or, the window's units all listed, every region -- an empty one
      //: where the window listed no token, its word stored by one lane
      const std::uint32_t ended = (state.end + kSlotTokens - 1) / kSlotTokens * kSlotTokens;
      const bool none = last & (ended == window_at);
      ops::store_shared_u32(
          none & (lane == 0)
              ? regions + static_cast<SmemAddr>(((ended / kSlotTokens) & (kRegions - 1)) * 4)
              : dead,
          region_word::kEnds);
      const std::uint32_t held =
          state.run
          + ((state.tile_tokens > 0u ? state.tile_tokens : 1u) - 1u) / kSlotTokens * kSlotTokens;
      const std::uint32_t until = last ? ended + (none ? kSlotTokens : 0u) : held;
#pragma unroll 1
      while (closed != until) {
        const std::uint32_t after = closed + kSlotTokens;
        close_slot<SIDE, LEVELS, WINDOW, STAMP>(
            sources, bases, table, list, closed, last & (after == until),
            slots + static_cast<SmemAddr>(place.slot * slot_bytes), routing_at, scales_at, word_at,
            full + static_cast<SmemAddr>(place.slot) * (2 * kEdge),
            posted + static_cast<SmemAddr>(place.slot) * kEdge, place.round, lane, stamps, stamped);
        place = next(place, depth);
        closed = after;
      }
      state.end = last ? until : state.end;
    }
    static_for<LEVELS>([&](auto l) {
      constexpr int kL = decltype(l)::value;
      bases.rows[kL] += static_cast<std::int64_t>(WINDOW / kRowTokens) * bases.tile_bytes[kL];
      if constexpr (SIDE == kPlanWrite) bases.scales[kL] += WINDOW;
    });
  }
}

//: @region supply.helper
//: THE VALUE LOADER, the supply's fourth warp: each slot a fold ring's warp posts, its value lines issued from its region of the ring's token
//: list and the slot's full edge arrived on their landing; the rings taken in turn as their slots are posted
template <int LEVELS, int SHARE, int WINDOW, int STAMP>
__device__ inline void supply_helper(const Args& a, const Call& c, int lane, const Shared& shared,
                                     Stamps<STAMP>& stamps) {
  constexpr int kPieces = SHARE * 2 / kLineBytes;
  const SmemAddr bars = shared.bars;
  //: THE VALUES' FACTS, held for the call: a token's stride, whether the lane's piece of a line is the head's own, and the lane's piece of the
  //: window's first token's line at the CTA's batch-head and slice (the write heads are no power of two: a division a call)
  const int piece = lane % kPieces, own = a.dv - c.slice * SHARE;
  const std::uint32_t stride = static_cast<std::uint32_t>(a.write_heads * a.dv * 2);
  const bool mine = piece < (own < SHARE ? own : SHARE) * 2 / kLineBytes;
  const std::uint8_t* const values = ops::pin_address(
      reinterpret_cast<const std::uint8_t*>(a.values)
      + static_cast<std::int64_t>(c.head / a.write_heads) * a.tokens * stride
      + (static_cast<std::int64_t>(c.head % a.write_heads) * a.dv + c.slice * SHARE) * 2
      + piece * kLineBytes);
  const std::uint32_t held =
      static_cast<std::uint32_t>(ops::warp_uniform(static_cast<int>(stride)));
  const int slot_bytes = ops::warp_uniform(c.write.bytes), depth = ops::warp_uniform(c.depth);
  const SmemAddr word_at = static_cast<SmemAddr>(ops::warp_uniform(c.write.word_at));
  const int windows = ops::warp_uniform(a.windows), rings = ops::warp_uniform(write_rings(c));
  const SmemAddr slots[kSideRings] = {
      shared.slots + static_cast<SmemAddr>(ops::warp_uniform(c.ring0_at)),
      shared.slots + static_cast<SmemAddr>(ops::warp_uniform(c.ring1_at))};
  const SmemAddr lists[kSideRings] = {
      shared.lists, shared.lists + static_cast<SmemAddr>(sizeof(TokenList<WINDOW>))};
  Place place[kSideRings] = {{0, 0}, {0, 0}};
  //: a ring's slots taken and its windows ended
  int taken[kSideRings] = {0, 0}, window[kSideRings] = {0, 0};
  const std::uint8_t* base[kSideRings] = {values, values};
  bool done[kSideRings];
#pragma unroll
  for (int r = 0; r < kSideRings; ++r) done[r] = windows == 0 || !(r < rings);

#pragma unroll 1
  while (!(done[0] && done[1])) {
    //: both rings' posted edges tested, then both answers taken: neither ring's test waits behind the other's slot
    bool posted[kSideRings];
#pragma unroll
    for (int r = 0; r < kSideRings; ++r) {
      posted[r] = ops::mbar_test(posted_edge(bars, r, place[r].slot),
                                 static_cast<std::uint32_t>(place[r].round & 1));
    }
#pragma unroll
    for (int r = 0; r < kSideRings; ++r) posted[r] = ops::lane_any(posted[r]) & !done[r];
#pragma unroll
    for (int r = 0; r < kSideRings; ++r) {
      if (!posted[r]) continue;
      const SmemAddr slot = slots[r] + static_cast<SmemAddr>(place[r].slot * slot_bytes);
      const SmemAddr word = slot + word_at;
      const int count = static_cast<int>(ops::load_shared_u32(word));
      const std::uint32_t flags = ops::load_shared_u32(word + 8);
      //: a slot's copies are its `take`, the wait for the next slot its `wait full`
      const bool stamped = stamped_window(window[r], windows);
      phase<STAMP>(stamps, sites::kTake, stamped);
      issue_values<SHARE>(base[r], held, mine, slot, slot_tokens<WINDOW>(lists[r], taken[r]), count,
                          lane);
      ops::mbar_arrive_landed(full_edge(bars, r, place[r].slot));
      phase<STAMP>(stamps, sites::kFull, stamped);
      place[r] = next(place[r], depth);
      taken[r] += 1;
      //: a slot that ends its window: the ring's values move a window on
      const bool ended = (flags & kWindowEnds) != 0u;
      window[r] += ended ? 1 : 0;
      base[r] =
          static_cast<const std::uint8_t*>(ops::gather_ptr(base[r], ended ? WINDOW * held : 0u));
      done[r] = window[r] == windows;
    }
  }
}

//: @region fold.state
//: A FOLD'S STATE in a thread's registers for the call (docs/specs/kernels/carry.md#register-budget): its accumulators, a 64-leaf block the
//: step's own fragment -- float `i` of a block is row `lane / 4 + 8 ((i / 2) % 2)` of its warp's 16, channel `8 (i / 4) + 2 (lane % 4) + i % 2` --
//: and its rows' den (`kDenStep`); a thread's two rows are its warp's leaves `2 (lane / 4)` and the next (`fold_rows`). FIXED by the
//: fold's 128 accumulators a thread: the blocks a warpgroup holds, half the box's leaves.
template <int SHARE>
inline constexpr int kBlockFloats = SHARE / 2;
template <int SHARE>
inline constexpr int kFoldBlocks = 128 / kBlockFloats<SHARE>;
//: FIXED by the tensor step: a block is the step's 64 rows (M), its leaves
inline constexpr int kBlockLeavesBits = 6;

//: THE DEN'S FORM a share (docs/specs/kernels/carry-readout.md#den): a tensor step's four accumulators a block where the fold's line holds
//: them, the 64-channel share -- float `i` row `(i / 2) % 2` of the thread's two, column `2 (lane % 4) + i % 2` of the step's eight, a
//: row's den its first column, the first lane's --; at 32 a row's sum of its thread's rounded coefficients, two a block
template <int SHARE>
inline constexpr bool kDenStep = SHARE == kWideShare;
template <int SHARE>
inline constexpr int kDenFloats = kDenStep<SHARE> ? 4 : 2;

template <int SHARE>
struct FoldState {
  float value[kFoldBlocks<SHARE>][kBlockFloats<SHARE>];
  float den[kFoldBlocks<SHARE>][kDenFloats<SHARE>];
};

//: FIXED by the step's batch load: a warp's 16 rows of a block are 16 digits of one level, a line of its bytes
inline constexpr int kWarpRowsBits = 4;

//: WHERE A LEVEL'S DIGIT IS IN A TILE'S PLACE (docs/specs/kernels/carry.md#fold-rows): the batch level's bits the lowest -- the last level
//: that holds a warp's 16 rows --, the others' above it, the last level's the lowest of them
template <int LEVELS>
struct TileFields {
  int at[LEVELS];
  int batch;
};

template <int LEVELS>
__device__ __forceinline__ TileFields<LEVELS> tile_fields(const Tiles<LEVELS>& t) {
  TileFields<LEVELS> f{};
  int tile_bits = 0;
  static_for<LEVELS>([&](auto l) { tile_bits += t.tile_bits[l]; });
  const int need = tile_bits < kWarpRowsBits ? tile_bits : kWarpRowsBits;
  int batch = 0, below = 0;
  static_for<LEVELS>([&](auto l) { batch = t.tile_bits[l] >= need ? decltype(l)::value : batch; });
  static_for<LEVELS>([&](auto l) { below = batch == decltype(l)::value ? t.tile_bits[l] : below; });
  static_for<LEVELS>([&](auto i) {
    constexpr int l = LEVELS - 1 - decltype(i)::value;
    const bool is = batch == l;
    f.at[l] = is ? 0 : below;
    below += is ? 0 : t.tile_bits[l];
  });
  f.batch = batch;
  return f;
}

//: THE LEAF OF A FOLD'S ROW, in the state's order: block `block` of the fold's accumulators is a block of one of its tiles -- its own tiles' in
//: turn, or, where a tile is both folds', the half of each tile's blocks its place's top bit tells -- at place `row` of the block; then the
//: leaf's digit a level (`tile_fields`), placed in the state's level order
template <int LEVELS>
struct Digits {
  int at[LEVELS];
};

template <int LEVELS>
__device__ __forceinline__ Digits<LEVELS> fold_digits(const Tiles<LEVELS>& t, bool split, int fold,
                                                      int block, int row) {
  int tile_bits = 0;
  static_for<LEVELS>([&](auto l) { tile_bits += t.tile_bits[l]; });
  //: a tile under a block's leaves is one block of it, its rows past the tile no leaf's
  const int over = tile_bits - kBlockLeavesBits - (split ? 1 : 0);
  const int held_bits = over > 0 ? over : 0;
  const int tile = box_tile(t, block >> held_bits, fold);
  const int in_tile =
      (((split ? fold << held_bits : 0) + (block & ((1 << held_bits) - 1))) << kBlockLeavesBits)
      + row;
  //: a level's digit: its tile's first, and its bits of the leaf's place in the tile
  const TileFields<LEVELS> fields = tile_fields(t);
  Digits<LEVELS> d{};
  static_for<LEVELS>([&](auto l) {
    d.at[l] = ((t.first[l] + ((tile >> t.stride_bits[l]) & t.digits[l])) << t.tile_bits[l])
              + ((in_tile >> fields.at[l]) & ((1 << t.tile_bits[l]) - 1));
  });
  return d;
}

template <int LEVELS>
__device__ __forceinline__ std::uint32_t fold_leaf(const Args& a, const Tiles<LEVELS>& t,
                                                   bool split, int fold, int block, int row) {
  const Digits<LEVELS> digit = fold_digits(t, split, fold, block, row);
  std::uint32_t leaf = 0u;
  static_for<LEVELS>([&](auto k) {
    const int l = a.order[k];
    int d = 0, bits = 0;
    static_for<LEVELS>([&](auto j) {
      d = l == j ? digit.at[j] : d;
      bits = l == j ? a.width_bits[j] : bits;
    });
    leaf = (leaf << bits) | static_cast<std::uint32_t>(d);
  });
  return leaf;
}

//: THE IMAGE'S PLACE of a leaf of digits `d` (docs/specs/kernels/carry.md#image-publish), the READOUT'S order: its read tile among the box's,
//: then its place in the tile by the read side's fields (`tile_fields`: the read tile's batch level's digits the lowest)
template <int LEVELS>
__device__ __forceinline__ std::uint32_t image_place(const Tiles<LEVELS>& read,
                                                     const Digits<LEVELS>& d) {
  const TileFields<LEVELS> fields = tile_fields(read);
  int tile = 0, in_tile = 0, leaf_bits = 0;
  static_for<LEVELS>([&](auto l) {
    tile |= ((d.at[l] >> read.tile_bits[l]) - read.first[l]) << read.stride_bits[l];
    in_tile |= (d.at[l] & ((1 << read.tile_bits[l]) - 1)) << fields.at[l];
    leaf_bits += read.tile_bits[l];
  });
  return static_cast<std::uint32_t>((tile << leaf_bits) | in_tile);
}

//: WHERE IN THE IMAGE row `column` of run `run` starts (`kImageHalf`): its first piece's line
template <int SHARE>
__device__ __forceinline__ std::uint32_t image_line(std::uint32_t run, std::uint32_t column) {
  return run * kImageRun<SHARE> + (column >> 3) * kImageHalf<SHARE> + (column & 7u) * kLineBytes;
}

//: WHERE A PLACE'S ROW STARTS: its run its place's 16, and in the run the column a readout step's batch load hands its digit -- a
//: reader's line's byte `4 t + j` is the step's K column `2 t + (j & 1) + 8 (j >> 1)`
//: (docs/specs/kernels/carry.md#image-layout). A sum of its bits' own bytes, so two places of no common bit add
template <int SHARE>
__device__ __forceinline__ std::uint32_t image_at(std::uint32_t place) {
  const std::uint32_t digit = place & 15u;
  return image_line<SHARE>(place >> 4, (digit >> 2) * 2u + (digit & 1u) + (digit & 2u) * 4u);
}

//: WHERE THE BITS 1 TO 3 OF A LEAF'S DIGIT ON THE FOLD'S BATCH LEVEL LIE in the image's order (`image_place`): in its read tile's place, or in
//: the tile's index. One that lies above a run skews the run (docs/specs/kernels/carry.md#image-layout)
struct SkewBits {
  int lies[3];
};

template <int LEVELS>
__device__ __forceinline__ SkewBits skew_bits(int batch, const Tiles<LEVELS>& read) {
  const TileFields<LEVELS> fields = tile_fields(read);
  int read_bits = 0, in_tile = 0, stride = 0, field = 0;
  static_for<LEVELS>([&](auto l) {
    read_bits += read.tile_bits[l];
    const bool is = batch == decltype(l)::value;
    in_tile = is ? read.tile_bits[l] : in_tile;
    stride = is ? read.stride_bits[l] : stride;
    field = is ? fields.at[l] : field;
  });
  SkewBits s{};
  static_for<3>([&](auto i) {
    constexpr int kBit = decltype(i)::value + 1;
    s.lies[i] = kBit >= in_tile ? read_bits + stride + kBit - in_tile : field + kBit;
  });
  return s;
}

//: A RUN'S SKEW, in lines: its place's bits that are those three
__device__ __forceinline__ std::uint32_t run_skew(const SkewBits& s, std::uint32_t run) {
  std::uint32_t skew = 0u;
  static_for<3>([&](auto i) {
    const bool above = s.lies[i] >= kLineBits;
    skew |= above ? (run >> (above ? s.lies[i] - kLineBits : 0) & 1u) << decltype(i)::value : 0u;
  });
  return skew;
}

//: THE PLACE IN ITS 16-DIGIT LINE of a tile's first digit on the batch level: 0, but for a tile under 16 leaves (a fold's one tile) 0 or 8
template <int LEVELS>
__device__ __forceinline__ int line_shift(const Tiles<LEVELS>& t, int batch, int tile) {
  int shift = 0;
  static_for<LEVELS>([&](auto l) {
    const int first = (t.first[l] + ((tile >> t.stride_bits[l]) & t.digits[l])) << t.tile_bits[l];
    shift = batch == decltype(l)::value ? first & (kLineBytes - 1) : shift;
  });
  return shift;
}

//: A FOLD THREAD'S ROWS (docs/specs/kernels/carry.md#fold-rows): a block's leaves are the block's first leaf (`block`, the warp's) with one of
//: the thread's two rows' bits (`mine`), its warp's line's digits `2 (lane / 4)` and the next; a row that is no leaf of its tile is `kNoRow`.
//: FIXED by a leaf's bits (a state is at most 2^32 leaves less one): every bit set is no leaf's
inline constexpr std::uint32_t kNoRow = 0xFFFFFFFFu;

template <int SHARE>
struct FoldRows {
  std::uint32_t block[kFoldBlocks<SHARE>];
  std::uint32_t mine[2];
  //: the blocks of its accumulators the fold's half of the box fills (a state under the accumulators' leaves fills fewer)
  int blocks;
};

//: the place in a block of the first of a thread's two rows; negative or past the tile's rows where they are no leaf of it
__device__ __forceinline__ int row_place(int warp, int column, int shift) {
  return warp * (1 << kWarpRowsBits) + 2 * column - shift;
}

template <int LEVELS, int SHARE>
__device__ __forceinline__ FoldRows<SHARE> fold_rows(const Args& a, const Tiles<LEVELS>& t,
                                                     bool split, int fold, int warp, int column) {
  FoldRows<SHARE> rows;
  static_for<kFoldBlocks<SHARE>>([&](auto b) {
    rows.block[b] = static_cast<std::uint32_t>(
        ops::warp_uniform(static_cast<int>(fold_leaf<LEVELS>(a, t, split, fold, b, 0))));
  });
  //: the thread's two rows' bits, each its own register: a row's leaf is one of the warp's values with one of the thread's, never two of the warp's
  int tile_bits = 0;
  static_for<LEVELS>([&](auto l) { tile_bits += t.tile_bits[l]; });
  const int rows_bits = tile_bits < kBlockLeavesBits ? tile_bits : kBlockLeavesBits;
  const int place =
      row_place(warp, column, line_shift(t, tile_fields(t).batch, box_tile(t, 0, fold)));
  const bool mine = static_cast<unsigned>(place) < (1u << rows_bits);
  static_for<2>([&](auto h) {
    rows.mine[h] =
        mine ? fold_leaf<LEVELS>(a, t, split, fold, 0, place + decltype(h)::value) ^ rows.block[0]
             : kNoRow;
  });
  const int over = tile_bits - kBlockLeavesBits - (split ? 1 : 0);
  rows.blocks = ops::warp_uniform(1 << (t.tiles_bits - (t.halves ? 1 : 0) + (over > 0 ? over : 0)));
  return rows;
}

//: THE CTA'S BATCH-HEAD'S PAGES in a state plane, formed once a role: a leaf's page is its atom from there, one widening multiply-add
template <int LEVELS, class Plane>
__device__ __forceinline__ Plane* head_pages(const Args& a, int head, Plane* plane) {
  int leaf_bits = 0;
  static_for<LEVELS>([&](auto l) { leaf_bits += a.width_bits[l]; });
  const state_page::Geometry g{static_cast<std::uint32_t>(a.stored)};
  return ops::pin_address(plane + (static_cast<std::int64_t>(head) << (leaf_bits - 4)) * g.atom());
}

//: THE FOLD'S ENTRY: a thread's rows of its fold's half of the box loaded from the state's plane into its accumulators -- a (leaf, 32-channel
//: group)'s s24 mantissas `hi << 8 | lo` at the group's exponent, exact in fp32 -- and each row's mass into the row's first lane; a call with no
//: state handed in starts from zero. A channel group past the stored width is zero (a second slice's of a 96-channel head). A ROW IS A BLOCK
//: (a loop of `trip`, one, trips): its loads are asked together and its words are accumulators before the next row's are asked, so a thread
//: at its register line holds one row's words. The first row's load is ordered after `first_after`.
template <int LEVELS, int SHARE>
__device__ __forceinline__ void fold_entry(const Args& a, const FoldRows<SHARE>& rows, int head,
                                           int slice, int lane, int trip, float first_after,
                                           FoldState<SHARE>& s) {
  const state_page::Geometry g{static_cast<std::uint32_t>(a.stored)};
  const int q = lane % 4, first = slice * SHARE, at = first + 2 * q;
  const bool loads = a.state_in != nullptr;
  const std::uint8_t* const pages = head_pages<LEVELS>(a, head, a.state_in);

  static_for<kFoldBlocks<SHARE>>([&](auto b) {
    static_for<2>([&](auto h) {
      constexpr int kHalf = decltype(h)::value;
      constexpr bool kFirst = decltype(b)::value == 0 && kHalf == 0;
#pragma unroll 1
      for (int once = trip; once > 0; --once) {
        const std::uint32_t bits = rows.block[b] | rows.mine[kHalf];
        const std::uint32_t leaf = kFirst ? ops::after(bits, first_after) : bits;
        //: a row past its tile, or a block the fold's half does not fill: nothing loaded, its accumulators zero
        const bool here = loads && decltype(b)::value < rows.blocks && rows.mine[kHalf] != kNoRow;
        const std::uint32_t r = leaf % state_page::kLeaves;
        const std::uint8_t* page = static_cast<const std::uint8_t*>(
            ops::gather_wide(pages, leaf / state_page::kLeaves, g.atom()));
        const std::uint32_t* tail = reinterpret_cast<const std::uint32_t*>(page + g.tail(r));
        const std::uint32_t mass = ops::load_global_u32_if(tail, here, 0u);
        const std::uint32_t exponents = ops::load_global_u32_if(tail + 1, here, 0u);
        s.den[b][kDenFloats<SHARE> / 2 * kHalf] =
            q == 0 && slice == 0 ? __uint_as_float(mass) : 0.0f;
        if constexpr (kDenStep<SHARE>) s.den[b][2 * kHalf + 1] = 0.0f;
        //: the row's two planes at the lane's first channel: a group's words are a constant past them, no address of its own
        const std::uint32_t* hi_row = static_cast<const std::uint32_t*>(
            ops::gather_ptr(page, g.hi(r) + 2u * static_cast<std::uint32_t>(at)));
        const std::uint32_t* lo_row = static_cast<const std::uint32_t*>(
            ops::gather_ptr(page, g.lo(r) + (static_cast<std::uint32_t>(at) & ~3u)));
        static_for<SHARE / 8>([&](auto k) {
          constexpr int kGroup = decltype(k)::value;
          const bool has = here && first + 8 * kGroup < a.stored;
          const std::uint32_t hi = ops::load_global_u32_if(hi_row + 4 * kGroup, has, 0u);
          const std::uint32_t lows = ops::load_global_u32_if(lo_row + 2 * kGroup, has, 0u);
          const std::uint32_t lo = lows >> (8u * (static_cast<std::uint32_t>(at) & 3u));
          const int e = static_cast<std::int8_t>(exponents >> (8 * ((first + 8 * kGroup) / 32)));
          const float unit = state_page::pow2(e);
          const int m0 = static_cast<std::int16_t>(hi) * 256 + static_cast<int>(lo & 0xFFu);
          const int m1 =
              static_cast<std::int16_t>(hi >> 16) * 256 + static_cast<int>(lo >> 8 & 0xFFu);
          s.value[b][4 * kGroup + 2 * kHalf] = static_cast<float>(m0) * unit;
          s.value[b][4 * kGroup + 2 * kHalf + 1] = static_cast<float>(m1) * unit;
        });
      }
    });
  });
}

//: THE FOLD'S EXIT: a thread's rows stored to the state's plane handed out -- a (leaf, 32-channel group)'s exponent from its largest magnitude
//: over the row's four lanes, each channel rounded once to its s24 mantissa at it, the hi and lo bytes a channel pair a store; the row's
//: exponents and (the first slice) its mass, the den's first column, by the row's first lane. Every store is predicated, none branched around, and A
//: ROW IS A BLOCK, as at the entry: its stores are issued before the next row's mantissas are formed.
template <int LEVELS, int SHARE>
__device__ __forceinline__ void fold_exit(const Args& a, const FoldRows<SHARE>& rows, int head,
                                          int slice, int lane, int trip,
                                          const FoldState<SHARE>& s) {
  const state_page::Geometry g{static_cast<std::uint32_t>(a.stored)};
  const int q = lane % 4, first = slice * SHARE, at = first + 2 * q;
  const bool stores = a.state_out != nullptr;
  //: the head read here: the plane's pages are formed at the exit, none of them the steps' to hold
  std::uint8_t* const pages = head_pages<LEVELS>(a, ops::opaque(head), a.state_out);

  static_for<kFoldBlocks<SHARE>>([&](auto b) {
    static_for<2>([&](auto h) {
      constexpr int kHalf = decltype(h)::value;
#pragma unroll 1
      for (int once = trip; once > 0; --once) {
        const std::uint32_t leaf = rows.block[b] | rows.mine[kHalf];
        const bool here = stores && decltype(b)::value < rows.blocks && rows.mine[kHalf] != kNoRow;
        const std::uint32_t r = leaf % state_page::kLeaves;
        std::uint8_t* page = static_cast<std::uint8_t*>(
            ops::gather_wide(pages, leaf / state_page::kLeaves, g.atom()));
        //: the den step's first column is the row's mass; a row's sums are its four lanes'
        float mass = s.den[b][kDenFloats<SHARE> / 2 * kHalf];
        if constexpr (!kDenStep<SHARE>) {
          mass += ops::lane_xor(mass, 1);
          mass += ops::lane_xor(mass, 2);
        }
        ops::store_global_u32_if(page + g.tail(r) + state_page::kMassAt, __float_as_uint(mass),
                                 here && q == 0 && slice == 0);
        std::uint8_t* hi_row = static_cast<std::uint8_t*>(
            ops::gather_ptr(page, g.hi(r) + 2u * static_cast<std::uint32_t>(at)));
        std::uint8_t* lo_row = static_cast<std::uint8_t*>(
            ops::gather_ptr(page, g.lo(r) + static_cast<std::uint32_t>(at)));
        static_for<SHARE / 32>([&](auto w) {
          constexpr int kWide = decltype(w)::value;
          const bool has = here && first + 32 * kWide < a.stored;
          float most = 0.0f;
          static_for<8>([&](auto i) {
            constexpr int kAt =
                4 * (4 * kWide + decltype(i)::value / 2) + 2 * kHalf + decltype(i)::value % 2;
            most = fmaxf(most, fabsf(s.value[b][kAt]));
          });
          most = fmaxf(most, ops::lane_xor(most, 1));
          most = fmaxf(most, ops::lane_xor(most, 2));
          const int e = state_page::group_exponent(most);
          ops::store_global_u8_if(page + g.tail(r) + state_page::kExpAt + first / 32 + kWide,
                                  static_cast<std::uint32_t>(e) & 0xFFu, has && q == 0);
          static_for<4>([&](auto k) {
            constexpr int kGroup = 4 * kWide + decltype(k)::value;
            const int m0 = state_page::mantissa(s.value[b][4 * kGroup + 2 * kHalf], e);
            const int m1 = state_page::mantissa(s.value[b][4 * kGroup + 2 * kHalf + 1], e);
            ops::store_global_u32_if(hi_row + 16 * kGroup,
                                     (static_cast<std::uint32_t>(m0 >> 8) & 0xFFFFu)
                                         | static_cast<std::uint32_t>(m1 >> 8) << 16,
                                     has);
            ops::store_global_u16_if(lo_row + 8 * kGroup,
                                     (static_cast<std::uint32_t>(m0) & 0xFFu)
                                         | (static_cast<std::uint32_t>(m1) & 0xFFu) << 8,
                                     has);
          });
        });
      }
    });
  });
}

//: @region fold.steps
//: A FOLD'S FACTS OF ITS CALL AND ITS TILES, each the warp's (docs/guides/registers.md) and PACKED: a word of the call (`call_word`), the head,
//: a word a level (`level_word`); a fact is read out of its word where it is used (`ops::opaque`), so no field is a register of its own
template <int LEVELS>
struct FoldFacts {
  std::uint32_t call;
  int head;
  std::uint32_t level[LEVELS];
};

//: THE CALL'S WORD: the write slot's routing planes a token (its parts follow from them, `slot_parts`), the rings' depth, the blocks the fold
//: holds of a tile (`1 << held`), which fold it is, whether a tile is both folds', the warp's first row of a block, the CTA's slice, the rows
//: a block has of a tile, the tile's first digit's place in its line on the batch level (`line_shift`), the blocks the fold fills
namespace call_word {
//: FIXED by the contract: the planes are under 32 (`kMostLines`), the depth at most 16, a tile at most 2^12 leaves
inline constexpr int kLinesBits = 5, kDepthBits = 5, kHeldBits = 4;
inline constexpr int kDepth = kLinesBits, kHeld = kDepth + kDepthBits, kFold = kHeld + kHeldBits;
inline constexpr int kSplit = kFold + 1, kWarp = kSplit + 1, kSlice = kWarp + 2, kRows = kSlice + 1;
inline constexpr int kShift = kRows + 3, kFilled = kShift + 1;

__device__ __forceinline__ int lines(std::uint32_t w) {
  return static_cast<int>(w) & ((1 << kLinesBits) - 1);
}

__device__ __forceinline__ int depth(std::uint32_t w) {
  return static_cast<int>(w >> kDepth) & ((1 << kDepthBits) - 1);
}

__device__ __forceinline__ int held(std::uint32_t w) {
  return static_cast<int>(w >> kHeld) & ((1 << kHeldBits) - 1);
}

__device__ __forceinline__ int fold(std::uint32_t w) { return static_cast<int>(w >> kFold) & 1; }

__device__ __forceinline__ bool split(std::uint32_t w) { return (w >> kSplit & 1u) != 0u; }

__device__ __forceinline__ int warp(std::uint32_t w) { return static_cast<int>(w >> kWarp) & 3; }

__device__ __forceinline__ int slice(std::uint32_t w) { return static_cast<int>(w >> kSlice) & 1; }

//: a block's rows that are its tile's leaves: 64, or the tile's where it is under a block
__device__ __forceinline__ int rows(std::uint32_t w) {
  return 1 << (static_cast<int>(w >> kRows) & 7);
}

//: the blocks of its accumulators the fold's half of the box fills
__device__ __forceinline__ int filled(std::uint32_t w) {
  return 1 << (static_cast<int>(w >> kFilled) & 3);
}

//: FIXED by a tile of eight leaves, half a line: its first digit's place is 0 or 8
__device__ __forceinline__ int shift(std::uint32_t w) {
  return static_cast<int>(w >> kShift & 1u) * (kLineBytes / 2);
}
}  // namespace call_word

//: A LEVEL'S WORD: where its digit is in a tile place (`at`, `bits`: `fold_leaf`'s field) and in a box's tile (`stride`, `digits`), the box's
//: first tile on it and its first plane of a slot's routing
namespace level_word {
//: FIXED by the contract: a level is at most 256 digits and a box 2^12 leaves, so a shift or a width is under 16 and a first tile under 256
inline constexpr int kField = 4, kFirstBits = 8;
inline constexpr int kBits = kField, kStride = 2 * kField, kDigits = 3 * kField;
inline constexpr int kFirst = 4 * kField, kPlane = 4 * kField + kFirstBits;

__device__ __forceinline__ int field(std::uint32_t w, int at) {
  return static_cast<int>(w >> at) & ((1 << kField) - 1);
}

__device__ __forceinline__ int first(std::uint32_t w) {
  return static_cast<int>(w >> kFirst) & ((1 << kFirstBits) - 1);
}

__device__ __forceinline__ int plane(std::uint32_t w) {
  return static_cast<int>(w >> kPlane) * kPlaneBytes;
}
}  // namespace level_word

template <int LEVELS>
__device__ __forceinline__ FoldFacts<LEVELS> fold_facts(const Call& c, const Tiles<LEVELS>& t,
                                                        int fold, int warp) {
  FoldFacts<LEVELS> f{};
  int tile_bits = 0, planes = 0, lines = 0;
  static_for<LEVELS>([&](auto l) {
    tile_bits += t.tile_bits[l];
    lines += t.tile_bits[l] > kLineBits ? 1 << (t.tile_bits[l] - kLineBits) : 1;
  });
  const int over = tile_bits - kBlockLeavesBits - (c.split ? 1 : 0);
  const TileFields<LEVELS> fields = tile_fields(t);
  const int shift = line_shift(t, fields.batch, box_tile(t, 0, fold));
  f.call = static_cast<std::uint32_t>(ops::warp_uniform(
      lines | c.depth << call_word::kDepth | (over > 0 ? over : 0) << call_word::kHeld
      | (tile_bits < kBlockLeavesBits ? tile_bits : kBlockLeavesBits) << call_word::kRows
      | fold << call_word::kFold | (c.split ? 1 : 0) << call_word::kSplit
      | warp % kGroupWarps << call_word::kWarp | c.slice << call_word::kSlice
      | (shift != 0 ? 1 : 0) << call_word::kShift
      | (t.tiles_bits - (t.halves ? 1 : 0) + (over > 0 ? over : 0)) << call_word::kFilled));
  f.head = ops::warp_uniform(c.head);

  int plane[LEVELS];
  static_for<LEVELS>([&](auto l) {
    plane[l] = planes;
    planes += t.tile_bits[l] > kLineBits ? 1 << (t.tile_bits[l] - kLineBits) : 1;
    f.level[l] = static_cast<std::uint32_t>(ops::warp_uniform(
        fields.at[l] | t.tile_bits[l] << level_word::kBits | t.stride_bits[l] << level_word::kStride
        | ops::bit_count(static_cast<std::uint32_t>(t.digits[l])) << level_word::kDigits
        | t.first[l] << level_word::kFirst | plane[l] << level_word::kPlane));
  });
  //: the batch level is ordered last; a word names its own planes
  static_for<LEVELS - 1>([&](auto l) {
    const bool along = fields.batch == decltype(l)::value;
    const std::uint32_t last = f.level[LEVELS - 1];
    f.level[LEVELS - 1] = along ? f.level[l] : last;
    f.level[l] = along ? last : f.level[l];
  });
  return f;
}

//: the place, in a level's planes, of the digit a place `in_tile` of a tile has on the level (its word `w`): its 16-digit block's plane and
//: its byte of a line. Additive over disjoint bits of `in_tile`: a block's part and a row's part are formed apart
__device__ __forceinline__ int plane_place(std::uint32_t w, int in_tile) {
  const int digit =
      (in_tile >> level_word::field(w, 0)) & ((1 << level_word::field(w, level_word::kBits)) - 1);
  return (digit >> kLineBits) * kPlaneBytes + (digit & (kLineBytes - 1));
}

//: A VALUE FORMED FROM EVERY ONE OF A FOLD'S FACTS AND ITS ROWS' LEAVES: what is ordered after it (`ops::after`) is ordered after they are the warp's
template <int LEVELS, int SHARE>
__device__ __forceinline__ float formed(const FoldFacts<LEVELS>& f, const FoldRows<SHARE>& rows) {
  int all = static_cast<int>(f.call) ^ f.head;
  static_for<LEVELS>([&](auto l) { all ^= static_cast<int>(f.level[l]); });
  static_for<kFoldBlocks<SHARE>>([&](auto b) { all ^= static_cast<int>(rows.block[b]); });
  return static_cast<float>(all);
}

//: FIXED by fp32: 2^23, whose float's bits plus an integer `n` under 2^23 are the float `2^23 + n`
inline constexpr std::uint32_t kWholeBits = 0x4B000000u;
inline constexpr float kWhole = 8388608.0f;

//: FIXED by the byte permute's selector: the low byte one of a word's four (add its place), the bytes above it 2^23's (`kWholeBits`) upper three
inline constexpr std::uint32_t kByteUnderWhole = 0x7650u;

//: A SLOT'S TOKENS' FACTORS FOR A WARP'S ROWS OF A BLOCK (docs/specs/kernels/carry.md#expansion-form), lane `l` tokens `l` and `l + 32`
//: (stride-16 on routing lines and bank-conflict-free on scales and stores, cutting shared-memory wavefronts in half)
template <int LEVELS>
__device__ __forceinline__ void token_factors(SmemAddr put,
                                              const SmemAddr (&rest)[LEVELS > 1 ? LEVELS - 1 : 1],
                                              SmemAddr scales, float unit) {
  float by[2];
  if constexpr (LEVELS == 1) {
    by[0] = ops::load_shared_f32(scales);
    by[1] = ops::load_shared_f32(scales + static_cast<SmemAddr>(kLanes * 4));
  } else if constexpr (LEVELS == 2) {
    const uint2 w0 = ops::load_shared_u64(scales);
    const uint2 w1 = ops::load_shared_u64(scales + static_cast<SmemAddr>(kLanes * 8));
    by[0] = __uint_as_float(w0.x) * __uint_as_float(w0.y);
    by[1] = __uint_as_float(w1.x) * __uint_as_float(w1.y);
  } else {
    static_for<2>([&](auto t) {
      const uint4 w = ops::load_shared_v4(
          scales + static_cast<SmemAddr>(decltype(t)::value * kLanes * 16));
      const float three = __uint_as_float(w.x) * __uint_as_float(w.y) * __uint_as_float(w.z);
      by[decltype(t)::value] = LEVELS == 3 ? three : three * __uint_as_float(w.w);
    });
  }
  std::uint32_t b0[2] = {1u, 1u}, b1[2] = {1u, 1u}, b2[2] = {0u, 0u};
  if constexpr (LEVELS > 1) {
    static_for<2>([&](auto t) {
      constexpr SmemAddr kAt = decltype(t)::value * kLanes * kLineBytes;
      b0[decltype(t)::value] = ops::load_shared_u8(rest[0] + kAt);
      if constexpr (LEVELS > 2) b1[decltype(t)::value] = ops::load_shared_u8(rest[1] + kAt);
      if constexpr (LEVELS > 3) b2[decltype(t)::value] = ops::load_shared_u8(rest[2] + kAt);
    });
  }
  float factor[2];
  static_for<2>([&](auto t) {
    constexpr int kT = decltype(t)::value;
    float f = by[kT] * unit;
    if constexpr (LEVELS > 1) {
      std::uint32_t both = b0[kT];
      if constexpr (LEVELS > 2) both *= b1[kT];
      f = fmaf(__uint_as_float(kWholeBits + both), f, -kWhole * f);
      if constexpr (LEVELS > 3) f *= __uint_as_float(kWholeBits + b2[kT]) - kWhole;
    }
    factor[kT] = f;
  });
  ops::store_shared_f32(put, factor[0]);
  ops::store_shared_f32(put + static_cast<SmemAddr>(kLanes * 4), factor[1]);
}

//: A FOLD WARP'S BLOCKS' TABLE, written once a call, a lane a block (docs/specs/kernels/carry.md#fold-graph): a level's line's place in a slot
//: of the block's tile, the warp's 16 rows' (a warp past the tile's rows takes the first's lines: its threads' factors are the zeros)
template <int LEVELS, int SHARE>
__device__ __forceinline__ void fold_table(const Tiles<LEVELS>& t, const FoldFacts<LEVELS>& f,
                                           int lane, SmemAddr table) {
  const std::uint32_t call = f.call;
  const SlotParts parts = slot_parts<LEVELS, SHARE>(kPlanWrite, call_word::lines(call));
  const int held_bits = call_word::held(call), fold = call_word::fold(call);
  const int warp_rows = call_word::warp(call) << kWarpRowsBits;
  const int rows_at = warp_rows < call_word::rows(call) ? warp_rows : 0;
  const int in_box = box_tile(t, lane >> held_bits, fold);
  const int in_tile =
      (((call_word::split(call) ? fold << held_bits : 0) + (lane & ((1 << held_bits) - 1)))
       << kBlockLeavesBits)
      + rows_at;
  std::uint32_t at[4] = {0u, 0u, 0u, 0u};
  static_for<LEVELS - 1>([&](auto l) {
    const std::uint32_t w = f.level[l];
    const int digits = (1 << level_word::field(w, level_word::kDigits)) - 1;
    const int first =
        ((level_word::first(w) + ((in_box >> level_word::field(w, level_word::kStride)) & digits))
         << level_word::field(w, level_word::kBits))
        & (kLineBytes - 1);
    at[decltype(l)::value] = static_cast<std::uint32_t>(parts.routing_at + level_word::plane(w)
                                                        + plane_place(w, in_tile) + first);
  });
  const std::uint32_t along = f.level[LEVELS - 1];
  at[3] = static_cast<std::uint32_t>(parts.routing_at + level_word::plane(along)
                                     + plane_place(along, in_tile));
  if (lane < kFoldBlocks<SHARE>) {
    ops::store_shared_vec16(table + static_cast<SmemAddr>(lane * sizeof(BlockRow)),
                            make_uint4(at[0], at[1], at[2], at[3]));
  }
}

//: a fold warp's leaves' table
__device__ __forceinline__ SmemAddr fold_leaves_at(SmemAddr leaves, std::uint32_t call) {
  return leaves
         + static_cast<SmemAddr>((call_word::fold(call) * kGroupWarps + call_word::warp(call))
                                 * sizeof(FoldLeaves));
}

//: A FOLD WARP'S LEAVES PUT at its head (`FoldLeaves`): a lane a block's, and each lane its own two rows'
template <int SHARE>
__device__ __forceinline__ void put_leaves(const FoldRows<SHARE>& rows, int lane, SmemAddr at) {
  std::uint32_t block = 0u;
  static_for<kFoldBlocks<SHARE>>(
      [&](auto b) { block = lane == decltype(b)::value ? rows.block[b] : block; });
  if (lane < kFoldBlocks<SHARE>) ops::store_shared_u32(at + static_cast<SmemAddr>(lane * 4), block);
  ops::store_shared_u32(at + static_cast<SmemAddr>((kMostBlocks + lane * 2) * 4), rows.mine[0]);
  ops::store_shared_u32(at + static_cast<SmemAddr>((kMostBlocks + lane * 2 + 1) * 4), rows.mine[1]);
}

//: THE SAME LEAVES TAKEN at its exit, the blocks it fills from its call's word
template <int SHARE>
__device__ __forceinline__ FoldRows<SHARE> take_leaves(SmemAddr at, int lane, std::uint32_t call) {
  FoldRows<SHARE> rows;
  static_for<kFoldBlocks<SHARE>>([&](auto b) {
    rows.block[b] = ops::load_shared_u32(at + static_cast<SmemAddr>(decltype(b)::value * 4));
  });
  const uint2 mine = ops::load_shared_u64(at + static_cast<SmemAddr>((kMostBlocks + lane * 2) * 4));
  rows.mine[0] = mine.x;
  rows.mine[1] = mine.y;
  rows.blocks = call_word::filled(call);
  return rows;
}

//: a fold warp's places in the image places' tile
__device__ __forceinline__ SmemAddr fold_places_at(SmemAddr places, std::uint32_t call) {
  return places
         + static_cast<SmemAddr>((call_word::fold(call) * kGroupWarps + call_word::warp(call))
                                 * sizeof(ImagePlaces));
}

//: a fold warp's table in the blocks' tile
__device__ __forceinline__ SmemAddr fold_table_at(SmemAddr blocks, std::uint32_t call) {
  return blocks
         + static_cast<SmemAddr>((call_word::fold(call) * kGroupWarps + call_word::warp(call))
                                 * kMostBlocks * sizeof(BlockRow));
}

//: a slot's facts in one value (`fold_steps`): its tile in its ring's order, its steps, whether it ends its window
namespace slot_word {
inline constexpr int kSteps = 24, kEnds = 28;
}

//: A BLOCK'S STEPS ON A SLOT, step `K` and those after it (docs/specs/kernels/carry.md#fold-graph): step `K + 1`'s batch load and factors
//: are issued at the top of step `K` before `K`'s expansion hides their latency; each half pair is packed in place to keep peak live
//: registers minimal; the mass under the step; the stage closed on every path
template <int SHARE, int K>
__device__ __forceinline__ void fold_block(float (&value)[kBlockFloats<SHARE>],
                                           float (&den)[kDenFloats<SHARE>],
                                           std::uint32_t (&operand)[2][4], std::uint64_t values,
                                           std::uint64_t ones, SmemAddr lines, SmemAddr factors,
                                           int steps, uint2 bytes, uint4 loaded) {
  [[maybe_unused]] uint2 next_bytes{};
  [[maybe_unused]] uint4 next_loaded{};
  if constexpr (K + 1 < kSlotTokens / kStepTokens) {
    next_bytes = ops::load_matrix_x2_transposed(
        lines + static_cast<SmemAddr>((K + 1) * kStepTokens * kLineBytes));
    next_loaded =
        ops::load_shared_v4(factors + static_cast<SmemAddr>((K + 1) * kStepTokens * 4));
  }
  std::uint32_t(&word)[4] = operand[K % 2];
  if constexpr (K >= 2) {
    ops::steps_wait<1>();
    static_for<4>([&](auto j) { ops::step_hold(word[j]); });
  }
  const float factor[4] = {__uint_as_float(loaded.x), __uint_as_float(loaded.y),
                           __uint_as_float(loaded.z), __uint_as_float(loaded.w)};
  static_for<2>([&](auto pair) {
    constexpr int kP = decltype(pair)::value;
    const std::uint32_t raw = kP == 0 ? bytes.x : bytes.y;
    const float f0 = factor[2 * kP], f1 = factor[2 * kP + 1];
    const float l0 = -kWhole * f0, l1 = -kWhole * f1;
    const float c00 = fmaf(__uint_as_float(ops::prmt(raw, kWholeBits, kByteUnderWhole)), f0, l0);
    const float c01 =
        fmaf(__uint_as_float(ops::prmt(raw, kWholeBits, kByteUnderWhole + 1)), f0, l0);
    const float c10 =
        fmaf(__uint_as_float(ops::prmt(raw, kWholeBits, kByteUnderWhole + 2)), f1, l1);
    const float c11 =
        fmaf(__uint_as_float(ops::prmt(raw, kWholeBits, kByteUnderWhole + 3)), f1, l1);
    word[2 * kP] = ops::pack_bf16x2(c00, c10);
    word[2 * kP + 1] = ops::pack_bf16x2(c01, c11);
  });
  ops::steps_fence();
  ops::step_ra_rows<SHARE>(
      value, word, ops::step_operand_on(values, K * kStepTokens * SHARE * 2 / kLineBytes), true);
  //: the den's step beside it, the same words on the ones; or a row's sum of the step's rounded words, under the step
  if constexpr (kDenStep<SHARE>) ops::step_ra_n8(den, word, ones, true);
  ops::steps_commit();
  if constexpr (!kDenStep<SHARE>) {
    static_for<2>([&](auto pair) {
      static_for<2>([&](auto h) {
        const std::uint32_t packed = word[2 * decltype(pair)::value + decltype(h)::value];
        den[h] += ops::pair_lo(packed) + ops::pair_hi(packed);
      });
    });
  }

  if constexpr (K + 1 < kSlotTokens / kStepTokens) {
    if (steps > K + 1) {
      fold_block<SHARE, K + 1>(value, den, operand, values, ones, lines, factors, steps, next_bytes,
                               next_loaded);
      return;
    }
  }
  ops::steps_wait<0>();
  static_for<K == 0 ? 1 : 2>([&](auto e) {
    static_for<4>([&](auto j) { ops::step_hold(operand[decltype(e)::value][decltype(j)::value]); });
  });
}

//: A FOLD WARP'S IMAGE PLACES WRITTEN, once a call, a lane a block and a lane an accumulator row (`ImagePlaces`): row `rho` of the warp's 16
//: is its leaf `2 (rho % 8) + rho / 8` (`fold_rows`). A ROW'S SKEW is its digit's bits 1 to 3 on the fold's batch level that lie above a
//: run in the image's order: the rows of one matrix store differ in those bits alone, so their lines are 8 bank groups
template <int LEVELS, int SHARE>
__device__ __forceinline__ void image_places(const Tiles<LEVELS>& write, const Tiles<LEVELS>& read,
                                             bool split, int fold, int warp, int lane,
                                             SmemAddr at) {
  int tile_bits = 0;
  static_for<LEVELS>([&](auto l) { tile_bits += write.tile_bits[l]; });
  const int rows_bits = tile_bits < kBlockLeavesBits ? tile_bits : kBlockLeavesBits;
  const int batch = tile_fields(write).batch;
  const int shift = line_shift(write, batch, box_tile(write, 0, fold));
  const int rho = lane % 16;
  const int place = row_place(warp, rho % 8, shift);
  const bool leaf = static_cast<unsigned>(place) < (1u << rows_bits);

  const SkewBits lies = skew_bits(batch, read);
  std::uint32_t skew = 0u;
  static_for<3>([&](auto i) {
    skew |= lies.lies[i] >= kLineBits
                ? static_cast<std::uint32_t>(rho % 8) & (1u << decltype(i)::value)
                : 0u;
  });

  const std::uint32_t first = image_place(read, fold_digits(write, split, fold, 0, 0));
  const std::uint32_t row =
      leaf ? image_at<SHARE>(image_place(read, fold_digits(write, split, fold, 0, place + rho / 8))
                             ^ first)
                 + skew * kLineBytes
           : kDeadRow
                 | image_line<SHARE>(
                     static_cast<std::uint32_t>(kDeadRuns + fold * kGroupWarps + warp),
                     static_cast<std::uint32_t>(rho));
  const std::uint32_t block =
      image_at<SHARE>(image_place(read, fold_digits(write, split, fold, lane % kMostBlocks, 0)));
  if (lane < kMostBlocks) {
    ops::store_shared_u32(at + static_cast<SmemAddr>(lane * 4), block);
  }
  if (lane < 16) {
    ops::store_shared_u32(at + static_cast<SmemAddr>((kMostBlocks + lane) * 4), row);
  }
}

//: A FOLD WARP'S IMAGE (docs/specs/kernels/carry.md#image-publish): each block of its accumulators it fills narrowed to bf16 and stored by
//: matrix stores, four matrices a store -- its accumulator rows 0-7 and 8-15 by two 8-channel pieces --, lane `l` the address of row
//: `l % 16`'s piece (`mine` that row's place, its block's added); and ITS DEN, the row's last piece, by one store of two matrices
//: (docs/specs/kernels/carry-readout.md#den). TWO STORES ARE A BLOCK OF THE SCHEDULE (`trip`, one): their packed words are the publish's
//: registers at the fold's line
template <int SHARE>
__device__ __forceinline__ void publish(const FoldState<SHARE>& s, SmemAddr image, SmemAddr places,
                                        std::uint32_t mine, int blocks, int lane, int trip) {
  std::uint32_t block_base[kFoldBlocks<SHARE>];
  static_for<kFoldBlocks<SHARE> / 4>([&](auto q) {
    const uint4 v = ops::load_shared_v4(places + static_cast<SmemAddr>(decltype(q)::value * 16));
    block_base[decltype(q)::value * 4 + 0] = v.x;
    block_base[decltype(q)::value * 4 + 1] = v.y;
    block_base[decltype(q)::value * 4 + 2] = v.z;
    block_base[decltype(q)::value * 4 + 3] = v.w;
  });
  static_for<kFoldBlocks<SHARE>>([&](auto b) {
    constexpr int kBlock = decltype(b)::value;
    if (kBlock < blocks) {
      const std::uint32_t base = block_base[kBlock];
      const std::uint32_t row = (mine & kDeadRow) != 0u ? mine & ~kDeadRow : base + mine;
      const SmemAddr to =
          image + static_cast<SmemAddr>(row) + static_cast<SmemAddr>((lane >> 4) * kPieceStride);
      const float(&d)[kBlockFloats<SHARE>] = s.value[kBlock];
      const float(&den)[kDenFloats<SHARE>] = s.den[kBlock];

      static_for<SHARE / 32>([&](auto pair) {
#pragma unroll 1
        for (int once = 0; once < trip; ++once) {
          //: the den beside the block's first stores: the den step's accumulators as they are (a row's den its first column), or a
          //: row's sum of its four lanes' in every column
          if constexpr (decltype(pair)::value == 0) {
            const SmemAddr den_at = image + static_cast<SmemAddr>(row)
                                    + static_cast<SmemAddr>(kValuePieces<SHARE> * kPieceStride);
            if constexpr (kDenStep<SHARE>) {
              ops::store_matrix_x2(den_at, ops::pack_bf16x2(den[0], den[1]),
                                   ops::pack_bf16x2(den[2], den[3]));
            } else {
              float sum[2] = {den[0], den[1]};
              static_for<2>([&](auto g) {
                sum[g] += ops::lane_xor(sum[g], 1);
                sum[g] += ops::lane_xor(sum[g], 2);
              });
              ops::store_matrix_x2(den_at, ops::pack_bf16x2(sum[0], sum[0]),
                                   ops::pack_bf16x2(sum[1], sum[1]));
            }
          }
          static_for<2>([&](auto h) {
            constexpr int kPiece = decltype(pair)::value * 2 + decltype(h)::value;
            constexpr int kAt = kPiece * 8;
            ops::store_matrix_x4(
                to + static_cast<SmemAddr>(kPiece * 2 * kPieceStride),
                ops::pack_bf16x2(d[kAt], d[kAt + 1]), ops::pack_bf16x2(d[kAt + 2], d[kAt + 3]),
                ops::pack_bf16x2(d[kAt + 4], d[kAt + 5]), ops::pack_bf16x2(d[kAt + 6], d[kAt + 7]));
          });
        }
      });
    }
  });
}

//: A FOLD'S WINDOWS (docs/specs/kernels/carry.md#fold-graph): its ring's slots in turn until one ends the window, each slot's tile's blocks
//: stepped under a branch the warp shares and the slot released behind its last step by every warp of the fold
template <int LEVELS, int SHARE, int STAMP>
__device__ __forceinline__ void fold_steps(const Args& a, const FoldFacts<LEVELS>& f, int lane,
                                           SmemAddr bars, SmemAddr slots, SmemAddr factors,
                                           SmemAddr blocks, SmemAddr ones_at, SmemAddr image,
                                           SmemAddr places, int trip, FoldState<SHARE>& s,
                                           Stamps<STAMP>& stamps) {
  //: THE THREAD'S OWN for the call: its line of a step's matrix rows, its two tokens' lines (`lane` and `lane + 32`), where it puts their
  //: factors and loads its four
  const int row_at = lane % 16 * kLineBytes;
  const int tokens_at = lane * kLineBytes;
  const std::uint32_t call = static_cast<std::uint32_t>(ops::opaque(static_cast<int>(f.call)));
  SmemAddr put, mine;
  {
    const int warp = call_word::warp(call);
    const SmemAddr table =
        factors + static_cast<SmemAddr>((call_word::fold(call) * kGroupWarps + warp) * kTableBytes);
    const bool leaf = static_cast<unsigned>(row_place(warp, lane / 4, call_word::shift(call)))
                      < static_cast<unsigned>(call_word::rows(call));
    const int factor_idx = (lane & 16) | ((lane & 6) << 1) | ((lane & 8) >> 2) | (lane & 1);
    put = table + static_cast<SmemAddr>(factor_idx * 4);
    mine = (leaf ? table : factors + static_cast<SmemAddr>(kZeroFactors * kTableBytes))
           + static_cast<SmemAddr>(lane % 4 * 16);
  }
  //: THE WARP'S OWN for the call: its ring's first slot and edges, a slot's size and parts' places, its blocks' table
  const SlotParts parts = slot_parts<LEVELS, SHARE>(kPlanWrite, call_word::lines(call));
  const int depth = call_word::depth(call), held_bits = call_word::held(call);
  const int ring = call_word::split(call) ? 0 : call_word::fold(call);
  const SmemAddr first = warp_held(slots + static_cast<SmemAddr>(ring * depth * parts.bytes));
  const SmemAddr edges = warp_held(full_edge(bars, ring, 0));
  const SmemAddr table = warp_held(fold_table_at(blocks, call));
  //: the den step's operand: the ones, two cores of eight lines
  const std::uint64_t ones = ops::step_operand(ones_at, ops::StepLines{8}, ops::StepLines{8});
  const int slot_bytes = ops::warp_uniform(parts.bytes);
  const int word_at = ops::warp_uniform(parts.word_at);
  const int scales_at = ops::warp_uniform(parts.scales_at);
  Place place{0, 0};

#pragma unroll 1
  for (int window = 0; window < a.windows; ++window) {
    const bool stamped = stamped_window(window, a.windows);
    phase<STAMP>(stamps, sites::kRest, !stamped && stamped_window(window - 1, a.windows));
    //: THE WINDOW'S IMAGE: the state as of its start, behind the readout's read of the window before, then handed to the readout's
    //: loads and its steps. Nothing of it is held across the slots: the lane is read again and its places loaded
    {
      //: formed here each window (`ops::opaque`): a value the compiler carries from above the slots is a register of the fold's line
      const std::uint32_t facts_now =
          static_cast<std::uint32_t>(ops::opaque(static_cast<int>(call)));
      const SmemAddr signals =
          image_ready(static_cast<SmemAddr>(ops::opaque(static_cast<int>(bars))));
      phase<STAMP>(stamps, sites::kImage, stamped);
      if (window > 0) {
        ops::mbar_wait_suspended(signals + static_cast<SmemAddr>(sizeof(std::uint64_t)),
                                 static_cast<std::uint32_t>(window - 1) & 1u);
      }
      phase<STAMP>(stamps, sites::kPublish, stamped);
      const SmemAddr mine_at = fold_places_at(places, facts_now);
      const std::uint32_t pictured =
          ops::load_shared_u32(mine_at + static_cast<SmemAddr>((kMostBlocks + lane % 16) * 4));
      publish<SHARE>(s, image, mine_at, pictured, call_word::filled(facts_now), lane, trip);
      ops::publish_fence();
      ops::async_fence();
      ops::mbar_arrive(signals);
    }
    bool ended = false;
#pragma unroll 1
    while (!ended) {
      const SmemAddr edge = edges + static_cast<SmemAddr>(place.slot * 2 * sizeof(std::uint64_t));
      phase<STAMP>(stamps, sites::kFull, stamped);
      ops::mbar_wait_suspended(edge, place.round & 1);
      phase<STAMP>(stamps, sites::kTake, stamped);
      const SmemAddr slot = first + static_cast<SmemAddr>(place.slot * slot_bytes);
      //: the slot's word, one load, its facts one value the warp shares (`slot_word`)
      const uint4 read = ops::load_shared_v4(slot + static_cast<SmemAddr>(word_at));
      //: start block 0's table load directly from `read.w` in parallel with `warp_uniform(facts)` and `values`
      const int tile_raw = static_cast<int>(read.w);
      const uint4 row0 = ops::load_shared_v4(
          table + static_cast<SmemAddr>(((tile_raw << held_bits) & (kMostBlocks - 1)) * sizeof(BlockRow)));
      const std::uint32_t facts = static_cast<std::uint32_t>(ops::warp_uniform(
          static_cast<int>(read.w | (read.x + (kStepTokens - 1)) / kStepTokens << slot_word::kSteps
                           | ((read.z & kWindowEnds) != 0u ? 1u : 0u) << slot_word::kEnds)));
      const int tile = static_cast<int>(facts & ((1u << slot_word::kSteps) - 1u));
      const int steps = static_cast<int>(facts >> slot_word::kSteps & 7u);
      const SmemAddr scales =
          slot + static_cast<SmemAddr>(scales_at + lane * kScaleStride<LEVELS>);
      //: the slot's value lines as a step's operand, formed once: a step's is lines on from it
      const std::uint64_t values = ops::step_operand_rows<SHARE>(slot);
      step<STAMP>(stamps, sites::kF1, stamped);

      if (steps > 0) {
        const int b0 = tile << held_bits;
        const int n_blocks = 1 << held_bits;
#pragma unroll 1
        for (int bi = 0; bi < n_blocks; ++bi) {
          const int b = b0 + bi;
          //: single compiled copy of block setup + token_factors shared across all blocks; direct switch jumps straight to the active block
          const uint4 row =
              bi == 0 ? row0
                      : ops::load_shared_v4(table + static_cast<SmemAddr>(b * sizeof(BlockRow)));
          const std::uint32_t at[3] = {row.x, row.y, row.z};
          SmemAddr rest[LEVELS > 1 ? LEVELS - 1 : 1];
          static_for<LEVELS - 1>([&](auto l) {
            rest[l] = slot + at[decltype(l)::value] + static_cast<SmemAddr>(tokens_at);
          });
          const SmemAddr lines = slot + row.w + static_cast<SmemAddr>(row_at);
          const uint2 bytes0 = ops::load_matrix_x2_transposed(lines);
          token_factors<LEVELS>(put, rest, scales, a.unit);
          const uint4 loaded0 = ops::load_shared_v4(mine);
          step<STAMP>(stamps, sites::kF2, stamped);
          std::uint32_t operand[2][4];
          uniform_switch<kFoldBlocks<SHARE>>(b, [&](auto block) {
            constexpr int kB = decltype(block)::value;
            fold_block<SHARE, 0>(s.value[kB], s.den[kB], operand, values, ones, lines, mine, steps,
                                 bytes0, loaded0);
          });
        }
      }
      step<STAMP>(stamps, sites::kF3, stamped);

      ops::mbar_arrive(edge + static_cast<SmemAddr>(sizeof(std::uint64_t)));
      ended = (facts >> slot_word::kEnds & 1u) != 0u;
      place = next(place, depth);
    }
  }
  static_for<kFoldBlocks<SHARE>>([&](auto b) {
    static_for<kBlockFloats<SHARE>>([&](auto i) { ops::step_hold(s.value[b][i]); });
    if constexpr (kDenStep<SHARE>) static_for<4>([&](auto i) { ops::step_hold(s.den[b][i]); });
  });
}

//: @region readout.places
//: A READOUT WARPGROUP'S PLACES WRITTEN, once a call by warp 0, a lane an entry a pass (`ReadPlaces`); `fold_batch` the fold tile's batch level.
template <int LEVELS, int SHARE>
__device__ __forceinline__ void read_places(int fold_batch, const Tiles<LEVELS>& read,
                                            SmemAddr image, int lane, SmemAddr at) {
  const SkewBits skew = skew_bits(fold_batch, read);
  const TileFields<LEVELS> fields = tile_fields(read);
  int leaf_bits = 0, batch_bits = 0;
  static_for<LEVELS>([&](auto l) {
    leaf_bits += read.tile_bits[l];
    batch_bits = fields.batch == decltype(l)::value ? read.tile_bits[l] : batch_bits;
  });
  const int step_bits = batch_bits < kLineBits ? batch_bits : kLineBits;

#pragma unroll 1
  for (int step = lane; step < kReadSteps + kReadChunk; step += kLanes) {
    const std::uint32_t place = static_cast<std::uint32_t>(step) << step_bits;
    ops::store_shared_u32(
        at + static_cast<SmemAddr>(step * 4),
        (image_at<SHARE>(place) + run_skew(skew, place >> kLineBits) * kLineBytes) / kLineBytes);
  }
#pragma unroll 1
  for (int tile = lane; tile < kRingTiles; tile += kLanes) {
    //: the low four bits of the tile's first digit a level: the others' in their order, the batch level's the top field
    std::uint32_t lows = 0u;
    static_for<LEVELS>([&](auto l) {
      constexpr int kL = decltype(l)::value;
      const std::uint32_t low =
          static_cast<std::uint32_t>(
              (read.first[l] + ((tile >> read.stride_bits[l]) & read.digits[l]))
              << read.tile_bits[l])
          & 15u;
      const int field = fields.batch == kL ? 3 : kL - (kL > fields.batch ? 1 : 0);
      lows |= low << (field * 4);
    });
    const std::uint32_t place = static_cast<std::uint32_t>(tile) << leaf_bits;
    const std::uint32_t tile_off = image_at<SHARE>(place)
                                   + run_skew(skew, place >> kLineBits) * kLineBytes
                                   - image_at<SHARE>(lows >> 12);
    const SmemAddr tile_addr = image + static_cast<SmemAddr>(tile_off);
    const ops::StepLines half_lines{kImageHalf<SHARE> / kLineBytes};
    const ops::StepLines piece_lines{kPieceStride / kLineBytes};
    const std::uint32_t tile_rows =
        static_cast<std::uint32_t>(ops::step_operand(tile_addr, half_lines, piece_lines));
    const std::uint32_t batch_low = lows >> 12;
    const std::uint32_t width = 1u << step_bits;
    std::uint32_t valid = 0u;
    for (std::uint32_t d = 0u; d < 16u; ++d) {
      if (d - batch_low < width) valid |= 1u << d;
    }
    const SmemAddr row = at + static_cast<SmemAddr>(kReadTileAt + tile * 8);
    ops::store_shared_u32(row, tile_rows);
    ops::store_shared_u32(row + 4, lows | (valid << 16));
  }

  //: the shape: lane `j` an other level's word, lane 3 the shape's own
  std::uint32_t word = 0u;
  int before = 0, batch_planes = 0;
  static_for<LEVELS>([&](auto l) {
    constexpr int kL = decltype(l)::value;
    const bool is = fields.batch == kL;
    batch_planes = is ? before : batch_planes;
    const bool mine = !is && kL - (kL > fields.batch ? 1 : 0) == lane;
    word = mine ? static_cast<std::uint32_t>((1 << read.tile_bits[l]) - 1)
                      | static_cast<std::uint32_t>(fields.at[l] - batch_bits) << read_other::kShift
                      | static_cast<std::uint32_t>(before) << read_other::kPlanes
                : word;
    before += read.tile_bits[l] > kLineBits ? 1 << (read.tile_bits[l] - kLineBits) : 1;
  });
  const std::uint32_t shape =
      static_cast<std::uint32_t>(batch_bits > kLineBits ? batch_bits - kLineBits : 0)
      | static_cast<std::uint32_t>(leaf_bits - batch_bits) << read_shape::kCombos
      | static_cast<std::uint32_t>(batch_planes) << read_shape::kPlanes
      | static_cast<std::uint32_t>(step_bits) << read_shape::kWidth;
  if (lane < 4) {
    ops::store_shared_u32(at + static_cast<SmemAddr>(kReadShapeAt + lane * 4),
                          lane == 3 ? shape : word);
  }
}

//: A READOUT WARPGROUP'S RING AND OUTPUT ROWS WRITTEN, once a call (`ReadPlaces`), lanes 0-3 the ring's words and 4-7 the output's
template <int SHARE>
__device__ __forceinline__ void read_facts(const Args& a, const Call& c, SmemAddr slots, int lane,
                                           SmemAddr at) {
  const int batch =
      static_cast<int>(static_cast<unsigned>(c.head) / static_cast<unsigned>(a.write_heads));
  const std::int64_t line =
      static_cast<std::int64_t>(batch) * a.tokens * (a.write_heads * a.read_heads)
      + (c.head - batch * a.write_heads) * a.read_heads;
  const int left = a.dv - c.slice * SHARE;
  const std::uint32_t word[8] = {
      slots + static_cast<SmemAddr>(ring_place(c, kSideRings)),
      static_cast<std::uint32_t>(c.read.bytes),
      static_cast<std::uint32_t>(c.read.word_at),
      static_cast<std::uint32_t>(c.depth),
      static_cast<std::uint32_t>(line),
      static_cast<std::uint32_t>(line >> 32),
      static_cast<std::uint32_t>(c.slice | (left > 0 ? (left + 7) / 8 : 0) << 1),
      0u};
  std::uint32_t mine = 0u;
  static_for<8>([&](auto i) { mine = lane == decltype(i)::value ? word[i] : mine; });
  if (lane < 8) ops::store_shared_u32(at + static_cast<SmemAddr>(kReadRingAt + lane * 4), mine);
}

//: @region readout.factors
//: A READER'S FACTORS FOR A PASS OF FOUR COMBINATIONS (docs/specs/kernels/carry.md#expansion-form): each lane forms two combinations
//: (`pass_base + half` and `pass_base + 2 + half`) with both shared byte loads issued together for ILP, zero at or past the slot's count
//: or combination count; `other` holds the call-invariant level words in uniform registers
template <int LEVELS>
__device__ __forceinline__ void reader_factors(
    const std::uint32_t (&other)[LEVELS > 1 ? LEVELS - 1 : 1], SmemAddr rows, std::uint32_t lows,
    int pass_base, int combos, int half, bool reader_live, float unit, float neg_unit,
    SmemAddr put) {
  const auto one = [&](int combo) {
    float f = unit;
    if constexpr (LEVELS > 1) {
      std::uint32_t both = 1u, third = 0u;
      static_for<LEVELS - 1>([&](auto j) {
        constexpr int kJ = decltype(j)::value;
        const std::uint32_t w = other[kJ];
        const std::uint32_t digit =
            (lows >> (kJ * 4) & 15u)
            + (static_cast<std::uint32_t>(combo >> read_other::shift(w)) & read_other::mask(w));
        const std::uint32_t byte = ops::load_shared_u8(
            rows
            + static_cast<SmemAddr>((read_other::planes(w) + (digit >> kLineBits)) * kPlaneBytes
                                    + (digit & 15u)));
        if constexpr (kJ < 2) {
          both *= byte;
        } else {
          third = byte;
        }
      });
      f = fmaf(__uint_as_float(kWholeBits + both), f, neg_unit);
      if constexpr (LEVELS > 3) f *= __uint_as_float(kWholeBits + third) - kWhole;
    }
    return reader_live && combo < combos ? f : 0.0f;
  };
  if constexpr (LEVELS == 2) {
    //: for LEVELS == 2, the single other level always has shift == 0 and mask == combos - 1, and `rows` already includes its plane offset
    const std::uint32_t low0 = lows & 15u;
    const std::uint32_t mk = static_cast<std::uint32_t>(combos - 1);
    const int c0 = pass_base + half;
    const int c1 = c0 + 2;
    const std::uint32_t d0 = low0 + (static_cast<std::uint32_t>(c0) & mk);
    const std::uint32_t d1 = low0 + (static_cast<std::uint32_t>(c1) & mk);
    const std::uint32_t b0 =
        ops::load_shared_u8(rows + static_cast<SmemAddr>((d0 >> kLineBits) * kPlaneBytes + (d0 & 15u)));
    const std::uint32_t b1 =
        ops::load_shared_u8(rows + static_cast<SmemAddr>((d1 >> kLineBits) * kPlaneBytes + (d1 & 15u)));
    const float f0 = fmaf(__uint_as_float(kWholeBits + b0), unit, neg_unit);
    const float f1 = fmaf(__uint_as_float(kWholeBits + b1), unit, neg_unit);
    ops::store_shared_f32(put, reader_live && c0 < combos ? f0 : 0.0f);
    if (combos > 2) {
      ops::store_shared_f32(put + static_cast<SmemAddr>(2 * kComboBytes),
                            reader_live && c1 < combos ? f1 : 0.0f);
    }
  } else {
    ops::store_shared_f32(put, one(pass_base + half));
    if (combos > 2) {
      ops::store_shared_f32(put + static_cast<SmemAddr>(2 * kComboBytes),
                            one(pass_base + 2 + half));
    }
  }
}

//: @region readout.steps
//: A READOUT STEP'S COLUMNS: the share's value columns and the den's piece, one step (docs/specs/kernels/carry-readout.md#den)
template <int SHARE>
inline constexpr int kReadColumns = SHARE + 8;

//: A READOUT THREAD'S SUMS of a slot: its two readers' channels of the share and the den's piece, a row's den its piece's first column
template <int SHARE>
struct ReadSums {
  float num[kReadColumns<SHARE> / 2];
};

//: A CHUNK'S K-STEPS, step `K` and those after it (docs/specs/kernels/carry-readout.md#readout-graph): ONE compiled copy of up to 4
//: K-steps, drained by its caller after optional overlap (`read_tokens`/slot release/`read_head` on the last chunk). Because each chunk
//: starts at a multiple of 4, step `K + 1`'s plane and factor offsets from `(plane_base, combo_base)` are call-invariant uniform constants
//: (`plane_off[K]`, `combo_off[K]`), collapsing per-step address math to `[base + UR]` loads.
template <int SHARE, int K>
__device__ __forceinline__ void read_steps(ReadSums<SHARE>& s, std::uint32_t (&operand)[2][4],
                                           std::uint32_t mask, SmemAddr plane_base,
                                           SmemAddr combo_base, const SmemAddr (&plane_off)[3],
                                           const SmemAddr (&combo_off)[3], std::uint32_t tile,
                                           int count, bool fresh, uint4 runs, uint2 bytes,
                                           uint2 pair) {
  const bool more_k = K + 1 < kReadChunk && count > K + 1;
  //: step K+1's loads issued at the top of step K from call-invariant offsets, hidden behind K's expansion and step
  [[maybe_unused]] uint2 next_bytes{}, next_pair{};
  if constexpr (K + 1 < kReadChunk) {
    next_bytes = ops::load_matrix_x2(plane_base + plane_off[K]);
    next_pair = ops::load_shared_u64(combo_base + combo_off[K]);
  }
  std::uint32_t(&word)[4] = operand[K % 2];
  if constexpr (K >= 2) {
    ops::steps_wait<1>();
    static_for<4>([&](auto j) { ops::step_hold(word[j]); });
  }
  //: a word a (reader, column pair): its two products formed and packed, none held past its word
  static_for<2>([&](auto r) {
    const bool lower = decltype(r)::value == 0;
    const float factor = __uint_as_float(lower ? pair.x : pair.y);
    const float less = -kWhole * factor;
    const std::uint32_t line = (lower ? bytes.x : bytes.y) & mask;
    static_for<2>([&](auto half) {
      constexpr int kAt = decltype(half)::value * 2;
      word[kAt + decltype(r)::value] = ops::pack_bf16x2(
          fmaf(__uint_as_float(ops::prmt(line, kWholeBits, kByteUnderWhole + kAt)), factor, less),
          fmaf(__uint_as_float(ops::prmt(line, kWholeBits, kByteUnderWhole + kAt + 1)), factor,
               less));
    });
  });
  const std::uint32_t run = K == 0   ? runs.x
                            : K == 1 ? runs.y
                            : K == 2 ? runs.z
                                     : runs.w;
  ops::steps_fence();
  //: the step's operand: the tile's first line and the K-step's from it in its low word; its strides the layout's, a constant
  const std::uint64_t rows =
      (ops::step_operand(SmemAddr{0}, ops::StepLines{kImageHalf<SHARE> / kLineBytes},
                         ops::StepLines{kPieceStride / kLineBytes})
       & ~std::uint64_t{0xffffffffu})
      | std::uint64_t{tile + run};
  ops::step_ra_rows<kReadColumns<SHARE>>(s.num, word, rows, K > 0 || !fresh);
  ops::steps_commit();

  if constexpr (K + 1 < kReadChunk) {
    if (more_k) {
      read_steps<SHARE, K + 1>(s, operand, mask, plane_base, combo_base, plane_off, combo_off, tile,
                               count, fresh, runs, next_bytes, next_pair);
    }
  }
}

//: @region readout.adds
//: THE READOUT'S OUTPUT FACTS, a word the warp's for the call: its slice and the 8-channel groups of it the head's `d_v` covers
namespace read_out {
//: FIXED by the word's encoding: the slice is its low bit and the groups' count the bits above it
inline constexpr int kGroups = 1;

__device__ __forceinline__ int slice(std::uint32_t w) { return static_cast<int>(w & 1u); }

__device__ __forceinline__ int groups(std::uint32_t w) { return static_cast<int>(w >> kGroups); }
}  // namespace read_out

//: A THREAD'S TWO READERS' TOKENS in a slot's region of the list, loaded raw before the slot is released so the `LDS.U16` latency is
//: hidden behind `read_head` and `read_drain`; out-of-range rows are masked to 0 in `read_adds`
__device__ __forceinline__ uint2 read_tokens(SmemAddr tokens, int index, int lane) {
  const int r = index * 16 + lane / 4;
  const std::uint32_t low = ops::load_shared_u16(tokens + static_cast<SmemAddr>(r * 2));
  const std::uint32_t high = ops::load_shared_u16(tokens + static_cast<SmemAddr>((r + 8) * 2));
  return uint2{low, high};
}

//: A SLOT'S ADDS (docs/specs/kernels/carry-readout.md#output-adds): `second` shuffled and every output pointer formed into distinct
//: registers via `gather_wide_here` BEFORE any `red.global` issues; reductions are lane-predicated (`red_global_add_*_if`) so pad rows
//: and unused den lanes never collide on `win_num[0]` or `win_den[row]` in L2, and `den` is issued first so `den_ptr` clears early
template <int SHARE, int WINDOW>
__device__ __forceinline__ void read_adds(const ReadSums<SHARE>& s, uint2 raw_listed, int index,
                                          int lane, int count, int heads, std::uint32_t dv_bytes,
                                          float* win_num, float* win_den, int slice, int groups) {
  if (index * 16 >= count) return;
  const int r = index * 16 + lane / 4;
  const bool live0 = r < count;
  const bool live1 = r + 8 < count;
  const bool full_warp = index * 16 + 16 <= count;
  const std::uint32_t lx = raw_listed.x;
  const std::uint32_t ly = raw_listed.y;
  const std::uint32_t row0 = (lx % WINDOW) * heads + lx / WINDOW;
  const std::uint32_t row1 = (ly % WINDOW) * heads + ly / WINDOW;
  float* const num_col =
      static_cast<float*>(ops::gather_ptr(win_num, static_cast<std::uint32_t>(lane % 4 * 8)));
  float* const sums0 =
      const_cast<float*>(static_cast<const float*>(ops::gather_wide_here(num_col, row0, dv_bytes)));
  float* const sums1 =
      const_cast<float*>(static_cast<const float*>(ops::gather_wide_here(num_col, row1, dv_bytes)));
  //: issue lane-guarded den reduction first into the empty LG queue (slice is warp-uniform, so slice != 0 skips SHFL + den_ptr completely)
  if (slice == 0) {
    const float second = ops::lane_up(s.num[kBlockFloats<SHARE> + 2], 1);
    const int h = lane & 1;
    float* const den_ptr = const_cast<float*>(
        static_cast<const float*>(ops::gather_wide_here(win_den, h != 0 ? row1 : row0, 4u)));
    const float den_val = h != 0 ? second : s.num[kBlockFloats<SHARE>];
    if ((lane & 2) == 0 && (h != 0 ? live1 : live0)) ops::red_global_add_f32(den_ptr, den_val);
  }
  if (__builtin_expect(groups >= SHARE / 8, 1)) {
    if (__builtin_expect(full_warp, 1)) {
      static_for<SHARE / 8>([&](auto j) {
        constexpr int kJ = decltype(j)::value;
        ops::red_global_add_v2_f32(sums0 + kJ * 8, s.num[4 * kJ], s.num[4 * kJ + 1]);
        ops::red_global_add_v2_f32(sums1 + kJ * 8, s.num[4 * kJ + 2], s.num[4 * kJ + 3]);
      });
    } else {
      if (live0) {
        static_for<SHARE / 8>([&](auto j) {
          constexpr int kJ = decltype(j)::value;
          ops::red_global_add_v2_f32(sums0 + kJ * 8, s.num[4 * kJ], s.num[4 * kJ + 1]);
        });
      }
      if (live1) {
        static_for<SHARE / 8>([&](auto j) {
          constexpr int kJ = decltype(j)::value;
          ops::red_global_add_v2_f32(sums1 + kJ * 8, s.num[4 * kJ + 2], s.num[4 * kJ + 3]);
        });
      }
    }
  } else {
    static_for<SHARE / 8>([&](auto j) {
      constexpr int kJ = decltype(j)::value;
      if (kJ < groups) {
        if (live0) ops::red_global_add_v2_f32(sums0 + kJ * 8, s.num[4 * kJ], s.num[4 * kJ + 1]);
        if (live1) {
          ops::red_global_add_v2_f32(sums1 + kJ * 8, s.num[4 * kJ + 2], s.num[4 * kJ + 3]);
        }
      }
    });
  }
}

//: @region readout.loop
//: WHERE THE READOUT'S TILES ARE from its places' tile, bytes: constants of the layout, so the readout holds one address
struct ReadTiles {
  int bars, lists, image, readers;
};

//: A SLOT'S HEAD, 100% warp-uniform registers: the slot waited full, its word read (its facts: its count, its tile, whether it ends the
//: window), and its tile placed by one load (already-encoded descriptor low word + packed lows and 16-bit valid mask); the lane's 4-byte
//: line mask is formed from `placed.y` inside the slot body so `head = after` writes zero vector registers after `read_adds`
struct ReadHead {
  std::uint32_t facts;
  SmemAddr slot;
  uint2 placed;
};

template <int STAMP>
__device__ __forceinline__ ReadHead read_head(SmemAddr places, SmemAddr bars, SmemAddr ring_first,
                                              int slot_bytes, SmemAddr word_at, Place place,
                                              Stamps<STAMP>& stamps, bool stamped) {
  phase<STAMP>(stamps, sites::kFull, stamped);
  ops::mbar_wait_suspended(full_edge(bars, kSideRings, place.slot), place.round & 1);
  phase<STAMP>(stamps, sites::kTake, stamped);
  ReadHead head{};
  head.slot = ring_first + static_cast<SmemAddr>(place.slot * slot_bytes);
  const uint4 word = ops::load_shared_v4(head.slot + word_at);
  //: load tile placement unconditionally from `word.y` in parallel with `warp_uniform(facts)`, then hoist placed.x/y into UR
  const uint2 raw_placed = ops::load_shared_u64(
      places + static_cast<SmemAddr>(kReadTileAt + static_cast<int>(word.y & 0x3Fu) * 8));
  head.facts = static_cast<std::uint32_t>(ops::warp_uniform(
      static_cast<int>(word.x | word.y << 8 | ((word.z & kWindowEnds) != 0u ? 1u : 0u) << 16)));
  head.placed.x = static_cast<std::uint32_t>(ops::warp_uniform(static_cast<int>(raw_placed.x)));
  head.placed.y = static_cast<std::uint32_t>(ops::warp_uniform(static_cast<int>(raw_placed.y)));
  return head;
}

//: THE READOUT (docs/specs/kernels/carry-readout.md#readout-graph), a readout warp `index` of its four: call-invariant ring, shape and
//: output facts hoisted once into uniform registers; a window at a time behind the folds' image, its ring's slots in turn
template <int LEVELS, int SHARE, int WINDOW, int STAMP>
__device__ __forceinline__ void readout(const Args& a, int index, int cta, int lane, SmemAddr base,
                                        const ReadTiles& tiles, const unsigned char* pictured,
                                        Stamps<STAMP>& stamps) {
  ReadSums<SHARE> sums{};
  std::uint32_t operand[2][4] = {};
  Place place{0, 0};

  //: call-invariant uniform facts hoisted once before the window loop
  const SmemAddr places = warp_held(base);
  const SmemAddr bars = warp_held(base + static_cast<SmemAddr>(tiles.bars));
  const SmemAddr factors =
      warp_held(base + static_cast<SmemAddr>(tiles.readers + index * kReadFactors * 4));
  const uint4 ring = ops::load_shared_v4(places + static_cast<SmemAddr>(kReadRingAt));
  const SmemAddr ring_first = static_cast<SmemAddr>(ops::warp_uniform(static_cast<int>(ring.x)));
  const int slot_bytes = ops::warp_uniform(static_cast<int>(ring.y));
  const SmemAddr word_at = static_cast<SmemAddr>(ops::warp_uniform(static_cast<int>(ring.z)));
  const int depth = ops::warp_uniform(static_cast<int>(ring.w));

  const std::uint32_t shape = static_cast<std::uint32_t>(ops::warp_uniform(
      static_cast<int>(ops::load_shared_u32(places + static_cast<SmemAddr>(kReadShapeAt + 12)))));
  const int line_bits = read_shape::line_bits(shape);
  const int line_mask = (1 << line_bits) - 1;
  SmemAddr plane_off[3];
  SmemAddr combo_off[3];
  static_for<3>([&](auto j) {
    constexpr int kStep = decltype(j)::value + 1;
    plane_off[j] = static_cast<SmemAddr>(ops::warp_uniform((kStep & line_mask) * kPlaneBytes));
    combo_off[j] = static_cast<SmemAddr>(ops::warp_uniform((kStep >> line_bits) * kComboBytes));
  });
  const int combos = 1 << read_shape::combo_bits(shape);
  const int passes = combos > kReadPassCombos ? combos >> 2 : 1;
  const int pass_steps = (combos > kReadPassCombos ? kReadPassCombos : combos) << line_bits;
  const SmemAddr batch_planes = static_cast<SmemAddr>(read_shape::planes(shape) * kPlaneBytes);
  std::uint32_t other_words[LEVELS > 1 ? LEVELS - 1 : 1];
  if constexpr (LEVELS > 1) {
    static_for<LEVELS - 1>([&](auto j) {
      const SmemAddr at = places + static_cast<SmemAddr>(kReadShapeAt + decltype(j)::value * 4);
      const int loaded = static_cast<int>(ops::load_shared_u32(at));
      other_words[j] = static_cast<std::uint32_t>(ops::warp_uniform(loaded));
    });
  }

  const uint4 out_row = ops::load_shared_v4(places + static_cast<SmemAddr>(kReadOutAt));
  const std::uint32_t out_lo =
      static_cast<std::uint32_t>(ops::warp_uniform(static_cast<int>(out_row.x)));
  const std::uint32_t out_hi =
      static_cast<std::uint32_t>(ops::warp_uniform(static_cast<int>(out_row.y)));
  const std::uint32_t out_word =
      static_cast<std::uint32_t>(ops::warp_uniform(static_cast<int>(out_row.z)));
  const std::int64_t base_line =
      static_cast<std::int64_t>(static_cast<std::uint64_t>(out_hi) << 32 | out_lo);
  const int heads = a.write_heads * a.read_heads;
  const int slice = read_out::slice(out_word);
  const int groups = read_out::groups(out_word);
  const std::uint32_t dv_bytes = static_cast<std::uint32_t>(a.dv) * 4u;
  const std::int64_t win_lines = static_cast<std::int64_t>(WINDOW) * heads;
  const std::int64_t win_num_step = win_lines * a.dv;
  float* win_num = a.num + base_line * a.dv + slice * SHARE;
  float* win_den = a.den + base_line;

  const SmemAddr mine = factors + static_cast<SmemAddr>(lane / 4 * 8);
  const SmemAddr factor_put =
      factors
      + static_cast<SmemAddr>((lane / 16) * kComboBytes + (lane % 8) * 8 + ((lane % 16) / 8) * 4);
  const float neg_unit = -kWhole * a.unit;
  const SmemAddr other0_planes =
      LEVELS == 2 ? static_cast<SmemAddr>(read_other::planes(other_words[0]) * kPlaneBytes)
                  : SmemAddr{0};

#pragma unroll 1
  for (int window = 0; window < a.windows; ++window) {
    bool stamped = false, rested = false;
    if constexpr (STAMP > 0) {
      const int now = ops::warp_uniform(stamped_window(window, a.windows) ? 1 : 0);
      const int before = ops::warp_uniform(stamped_window(window - 1, a.windows) ? 1 : 0);
      stamped = now != 0;
      rested = (before & ~now & 1) != 0;
    }
    phase<STAMP>(stamps, sites::kRest, rested);
    phase<STAMP>(stamps, sites::kImage, stamped);
    ops::mbar_wait_suspended(image_ready(bars), static_cast<std::uint32_t>(window) & 1u);
    //: the call's last image, where the fold's test records it (`dump`'s region past the rings')
    if (index == 0 && window + 1 == a.windows && a.dump != nullptr
        && a.dump_bytes >= kImageBytes<SHARE>) {
      std::uint8_t* to = a.dump + (static_cast<std::int64_t>(cta) * kDumps + kRings) * a.dump_bytes;
#pragma unroll 1
      for (int at = 0; at < kImageBytes<SHARE> / kLineBytes; at += kLanes) {
        ops::copy_shared_to_global_16b(to + (at + lane) * kLineBytes,
                                       pictured + (at + lane) * kLineBytes);
      }
    }
    ReadHead head =
        read_head<STAMP>(places, bars, ring_first, slot_bytes, word_at, place, stamps, stamped);
#pragma unroll 1
    while (true) {
      const int count = static_cast<int>(head.facts & 0xFFu);
      const bool ended = (head.facts >> 16 & 1u) != 0u;
      if (count == 0) {
        ops::mbar_arrive(full_edge(bars, kSideRings, place.slot)
                         + static_cast<SmemAddr>(sizeof(std::uint64_t)));
        place = next(place, depth);
        if (ended) {
          ops::mbar_arrive(image_read(bars));
          break;
        }
        head = read_head<STAMP>(places, bars, ring_first, slot_bytes, word_at, place, stamps,
                                stamped);
        continue;
      }
      const Place next_place = next(place, depth);
      uint2 listed;
      ReadHead after;
      const SmemAddr rows =
          head.slot + static_cast<SmemAddr>((index * 16 + (lane & 15)) * kLineBytes);
      const SmemAddr factor_rows = LEVELS == 2 ? rows + other0_planes : rows;
      const SmemAddr lines = rows + batch_planes;
      const bool reader_live = index * 16 + (lane & 15) < count;
      const std::uint32_t nib = (head.placed.y >> (16 + (lane % 4) * 4)) & 0xFu;
      const std::uint32_t mask = ((nib * 0x00204081u) & 0x01010101u) * 0xFFu;
      int pass = 0;
#pragma unroll 1
      do {
        const int pass_start = pass * pass_steps;
        const int pass_end = pass_start + pass_steps;
        reader_factors<LEVELS>(other_words, factor_rows, head.placed.y, pass * kReadPassCombos,
                               combos, lane >> 4, reader_live, a.unit, neg_unit, factor_put);
        int k = pass_start;
#pragma unroll 1
        do {
          const SmemAddr plane_base =
              lines + static_cast<SmemAddr>((k & line_mask) * kPlaneBytes);
          const SmemAddr combo_base =
              mine
              + static_cast<SmemAddr>(((k >> line_bits) & (kReadPassCombos - 1)) * kComboBytes);
          const uint4 runs = ops::load_shared_v4(places + static_cast<SmemAddr>(k * 4));
          const uint2 bytes = ops::load_matrix_x2(plane_base);
          const uint2 pair = ops::load_shared_u64(combo_base);
          const int chunk_n = pass_end - k < kReadChunk ? pass_end - k : kReadChunk;
          read_steps<SHARE, 0>(sums, operand, mask, plane_base, combo_base, plane_off, combo_off,
                               head.placed.x, chunk_n, k == 0, runs, bytes, pair);
          //: on the slot's last chunk, overlap token loads, slot release, and the next slot's head under the WGMMA drain
          if (pass + 1 == passes && k + kReadChunk >= pass_end) {
            const SmemAddr token_list =
                places + static_cast<SmemAddr>(tiles.lists + kSideRings * sizeof(TokenList<WINDOW>));
            listed = read_tokens(slot_tokens<WINDOW>(token_list, place.round * depth + place.slot),
                                 index, lane);
            ops::mbar_arrive(full_edge(bars, kSideRings, place.slot)
                             + static_cast<SmemAddr>(sizeof(std::uint64_t)));
            if (!ended) {
              after = read_head<STAMP>(places, bars, ring_first, slot_bytes, word_at, next_place,
                                       stamps, stamped);
            }
          }
          ops::steps_wait<0>();
          static_for<kReadColumns<SHARE> / 2>([&](auto i) { ops::step_hold(sums.num[i]); });
          static_for<2>([&](auto b) {
            static_for<4>([&](auto j) {
              ops::step_hold(operand[decltype(b)::value][decltype(j)::value]);
            });
          });
          k += kReadChunk;
        } while (k < pass_end);
        ++pass;
      } while (pass < passes);
      place = next_place;
      if (ended) ops::mbar_arrive(image_read(bars));
      read_adds<SHARE, WINDOW>(sums, listed, index, lane, count, heads, dv_bytes, win_num, win_den,
                               slice, groups);
      if (ended) break;
      head = after;
    }
    win_num += win_num_step;
    win_den += win_lines;
  }
}

//: @region consumers
//: A STUB CONSUMER'S TAKE OF A SLOT: the slot waited full, its word read, the slot and then its tokens (its region of the ring's token list, at
//: `tokens`) copied out where the supply's test records them (`dump`, this consumer the ring's first), and released. Returns whether the slot
//: ends its window.
template <int STAMP>
__device__ inline bool take_slot(const Args& a, const Call& c, int ring, Place place,
                                 SmemAddr tokens, bool records, int cta, std::int64_t& recorded,
                                 int lane, SmemAddr bars, unsigned char* room,
                                 Stamps<STAMP>& stamps, bool stamped) {
  //: the ring's slot and place, selected: a consumer's ring is the call's
  const bool writes = ring < kSideRings;
  const int slot_bytes = writes ? c.write.bytes : c.read.bytes,
            word_at = writes ? c.write.word_at : c.read.word_at;
  phase<STAMP>(stamps, sites::kFull, stamped);
  ops::mbar_wait_suspended(full_edge(bars, ring, place.slot), place.round & 1);
  phase<STAMP>(stamps, sites::kTake, stamped);
  const unsigned char* slot = room + ring_place(c, ring) + place.slot * slot_bytes;
  const std::uint32_t flags = ops::load_shared_u32(ops::smem_addr(slot + word_at + 8));
  constexpr int kTokenBytes = kSlotTokens * 2;
  if (records && a.dump != nullptr && recorded + slot_bytes + kTokenBytes <= a.dump_bytes) {
    std::uint8_t* to =
        a.dump + (static_cast<std::int64_t>(cta) * kDumps + ring) * a.dump_bytes + recorded;
    const int lines = slot_bytes / kLineBytes;
#pragma unroll 1
    for (int at = 0; at < lines; at += kLanes) {
      const int line = at + lane < lines ? at + lane : lines - 1;
      ops::copy_shared_to_global_16b(to + line * kLineBytes, slot + line * kLineBytes);
    }
    //: the slot's tokens, a lane a line of them (the lanes past them the last again)
    const std::int64_t listed =
        static_cast<std::int64_t>(tokens) - static_cast<std::int64_t>(ops::smem_addr(room));
    const int line = lane < kTokenBytes / kLineBytes ? lane : kTokenBytes / kLineBytes - 1;
    ops::copy_shared_to_global_16b(to + slot_bytes + line * kLineBytes,
                                   room + listed + line * kLineBytes);
    recorded += slot_bytes + kTokenBytes;
  }
  ops::mbar_arrive(empty_edge(bars, ring, place.slot));
  //: one answer for the warp: the consumer's loop is bounded by it
  return ops::lane_any((flags & kWindowEnds) != 0u);
}

//: A STUB CONSUMER of one ring, a window at a time: its slots in turn until one ends the window
template <int WINDOW, int STAMP>
__device__ inline void stub_consumer(const Args& a, const Call& c, int ring, bool records, int cta,
                                     int lane, SmemAddr bars, SmemAddr lists, unsigned char* room,
                                     Stamps<STAMP>& stamps) {
  const SmemAddr list = lists + static_cast<SmemAddr>(ring * sizeof(TokenList<WINDOW>));
  Place place{0, 0};
  int taken = 0;
  std::int64_t recorded = 0;
#pragma unroll 1
  for (int window = 0; window < a.windows; ++window) {
    const bool stamped = stamped_window(window, a.windows);
    phase<STAMP>(stamps, sites::kRest, !stamped && stamped_window(window - 1, a.windows));
    bool ended = false;
#pragma unroll 1
    while (!ended) {
      ended = take_slot<STAMP>(a, c, ring, place, slot_tokens<WINDOW>(list, taken), records, cta,
                               recorded, lane, bars, room, stamps, stamped);
      place = next(place, c.depth);
      taken += 1;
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
  //: THE SLOTS START ON A VALUE OPERAND'S 8-ROW GROUP of the shared window (`ops::step_operand_rows`): the bytes before it are no slot's
  unsigned char* const tile = Smem::template get<Slots>();
  const int skew = static_cast<int>((0u - ops::smem_addr(tile)) & (kValueGroup<SHARE> - 1));
  unsigned char* const room = tile + skew;
  const Shared shared{ops::smem_addr(Smem::template get<Bars>()),
                      ops::smem_addr(Smem::template get<Tables>()),
                      ops::smem_addr(Smem::template get<Lists>()),
                      ops::smem_addr(Smem::template get<Factors>()),
                      ops::smem_addr(Smem::template get<Blocks>()),
                      ops::smem_addr(Smem::template get<Ones>()),
                      ops::smem_addr(Smem::template get<Places>()),
                      ops::smem_addr(Smem::template get<Image>()) + kImageGuard<SHARE>,
                      ops::smem_addr(room)};
  const SmemAddr bars = shared.bars;
  const int room_bytes = static_cast<int>(Smem::template kCount<Slots>) - skew;
  //: a ring of one slot is served (docs/specs/kernels/carry.md#shared-memory), so every plan fits: its tiles are within these
  static_assert(Smem::template kCount<Slots> - kValueGroup<SHARE>
                    >= kSideRings * slot_parts<LEVELS, SHARE>(kPlanWrite, kMostLines<LEVELS>).bytes
                           + slot_parts<LEVELS, SHARE>(kPlanRead, kMostLines<LEVELS>).bytes,
                "a slot a ring fits the slots' tile at the widest tiles");
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
  for (int line = tid; line < room_bytes / kLineBytes; line += kThreads) {
    ops::store_shared_vec16(ops::smem_addr(room + line * kLineBytes), zero);
  }
  //: the image and its guards: a readout step of a narrow tile reads rows no fold writes, which must be finite
#pragma unroll 1
  for (int line = tid; line < (kImageBytes<SHARE> + 2 * kImageGuard<SHARE>) / kLineBytes;
       line += kThreads) {
    ops::store_shared_vec16(
        ops::smem_addr(Smem::template get<Image>()) + static_cast<SmemAddr>(line * kLineBytes),
        zero);
  }
  //: the factors' table of zeros, a thread a line
  if (tid < kTableBytes / kLineBytes) {
    ops::store_shared_vec16(
        shared.factors + static_cast<SmemAddr>(kZeroFactors * kTableBytes + tid * kLineBytes),
        zero);
  }
  //: the den step's ones, a thread a line
  if (tid < kOnesWords * 4 / kLineBytes) {
    ops::store_shared_vec16(shared.ones + static_cast<SmemAddr>(tid * kLineBytes),
                            make_uint4(kOnePair, kOnePair, kOnePair, kOnePair));
  }
  //: the zeros and the ones are a step's to read: handed to the tensor pipe's view of the room
  ops::async_fence();
  ops::dependency_wait();
  const CarryPlan plan = *reinterpret_cast<const CarryPlan*>(a.workspace);
  const Call c = call_of<LEVELS, SHARE>(a, plan, cta, room_bytes);
  //: a slot's full edge is its supply warp's lanes' copies landed; its empty edge its releasing warps' lanes
  if (tid < kRings * kMostDepth) {
    const int ring = tid / kMostDepth, slot = tid % kMostDepth;
    //: a fold ring's slot is full on its supply warp's copies and the value loader's
    ops::mbar_init(full_edge(bars, ring, slot), kLanes * (ring < kSideRings ? 2 : 1));
    ops::mbar_init(posted_edge(bars, ring, slot), kLanes);
    //: a stateful arm's fold or readout releases a slot with all its warps (no warp is picked by a branch in its steps' loop); a stub with
    //: its first
    ops::mbar_init(
        empty_edge(bars, ring, slot),
        static_cast<std::uint32_t>(kLanes * releasers(c, ring) * (STATE != 0 ? kGroupWarps : 1)));
  }
  //: the image is ready on both folds' warps' lanes and read on the readout's
  if (tid == 0) {
    ops::mbar_init(image_ready(bars), kLanes * 2 * kGroupWarps);
    ops::mbar_init(image_read(bars), kLanes * kGroupWarps);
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
    //: THE ROLE'S OWN PLAN AND CALL, formed behind its register count: nothing formed before it is held across it
    const CarryPlan mine = *reinterpret_cast<const CarryPlan*>(a.workspace + ops::opaque(0));
    const Call here = call_of<LEVELS, SHARE>(a, mine, ops::opaque(cta), room_bytes);
    const Shared places = held(shared);
    const int ring = warp - kSupplyWarp;
    phase<STAMP>(stamps, sites::kHead, true);
    if (ring < write_rings(here)) {
      supply_ring<kPlanWrite, LEVELS, SHARE, WINDOW, STAMP>(a, mine, here, ring, lane, places,
                                                            stamps);
    } else if (ring == kSideRings) {
      supply_ring<kPlanRead, LEVELS, SHARE, WINDOW, STAMP>(a, mine, here, ring, lane, places,
                                                           stamps);
    } else if (ring > kSideRings) {
      supply_helper<LEVELS, SHARE, WINDOW, STAMP>(a, here, lane, places, stamps);
    }
  } else if (warp >= kReadWarp) {
    ops::registers_down<kReadRegisters>();
    const CarryPlan mine = *reinterpret_cast<const CarryPlan*>(a.workspace + ops::opaque(0));
    const Call here = call_of<LEVELS, SHARE>(a, mine, ops::opaque(cta), room_bytes);
    //: a stateful arm's readout is its four warps'; a stateless arm's is a stub, its first warp
    if constexpr (STATE != 0) {
      //: the warp's place among the readout's, a value the warp shares: held for the call in no thread's register
      const int index = ops::warp_uniform(warp - kReadWarp);
      //: the readout's tiles from its places' tile: constants of the layout
      const unsigned char* const steps =
          reinterpret_cast<const unsigned char*>(Smem::template get<Steps>());
      const auto from = [&](const void* tile) {
        return static_cast<int>(reinterpret_cast<const unsigned char*>(tile) - steps);
      };
      const unsigned char* const pictured =
          reinterpret_cast<const unsigned char*>(Smem::template get<Image>()) + kImageGuard<SHARE>;
      const ReadTiles tiles{from(Smem::template get<Bars>()), from(Smem::template get<Lists>()),
                            from(pictured), from(Smem::template get<Readers>())};
      //: the readout's own tile, shared across the four readout warps and written once by warp 0
      const SmemAddr places = ops::smem_addr(Smem::template get<Steps>());
      if (index == 0) {
        read_facts<SHARE>(a, here, shared.slots, lane, places);
        const int fold_batch =
            ops::warp_uniform(tile_fields(side_tiles<kPlanWrite, LEVELS>(a, mine, here)).batch);
        read_places<LEVELS, SHARE>(fold_batch, side_tiles<kPlanRead, LEVELS>(a, mine, here),
                                   shared.image, lane, places);
      }
      ops::rendezvous_group(1, kGroupWarps * kLanes);
      phase<STAMP>(stamps, sites::kHead, true);
      readout<LEVELS, SHARE, WINDOW, STAMP>(a, index, cta, lane, places, tiles, pictured, stamps);
    } else if (takes) {
      phase<STAMP>(stamps, sites::kHead, true);
      stub_consumer<WINDOW, STAMP>(a, here, kSideRings, true, cta, lane, held(bars),
                                   held(shared.lists), room, stamps);
    }
  } else {
    ops::registers_up<kFoldRegisters>();
    //: a fold's ring is its own, or the one both read (the first fold the one that records it)
    const int fold = warp / kGroupWarps;
    const CarryPlan mine = *reinterpret_cast<const CarryPlan*>(a.workspace + ops::opaque(0));
    const Call here = call_of<LEVELS, SHARE>(a, mine, ops::opaque(cta), room_bytes);
    //: a stateful arm's fold holds its half of the box from its entry to its exit and steps its slots into it; a stateless arm's is a stub
    if constexpr (STATE != 0) {
      //: the fold's facts and its rows' leaves, the warp's: beside its accumulators a fold thread has few registers of its own
      const Tiles<LEVELS> tiles = side_tiles<kPlanWrite, LEVELS>(a, mine, here);
      const FoldFacts<LEVELS> facts = fold_facts<LEVELS>(here, tiles, fold, warp);
      const FoldRows<SHARE> rows =
          fold_rows<LEVELS, SHARE>(a, tiles, here.split, fold, warp % kGroupWarps, lane / 4);
      //: one, a trip count the compiler cannot see and the warp shares: each row of the state's load and store is a block of its own
      const int trip = ops::warp_uniform(ops::once(true));
      fold_table<LEVELS, SHARE>(tiles, facts, lane,
                                fold_table_at(warp_held(shared.blocks), facts.call));
      image_places<LEVELS, SHARE>(tiles, side_tiles<kPlanRead, LEVELS>(a, mine, here), here.split,
                                  fold, warp % kGroupWarps, lane,
                                  fold_places_at(warp_held(shared.places), facts.call));
      put_leaves<SHARE>(rows, lane,
                        fold_leaves_at(ops::smem_addr(Smem::template get<Leaves>()), facts.call));
      FoldState<SHARE> state;
      phase<STAMP>(stamps, sites::kEntry, true);
      fold_entry<LEVELS, SHARE>(a, rows, facts.head, call_word::slice(facts.call), lane, trip,
                                formed(facts, rows), state);
      //: the lane read again from the hardware's own register: nothing of the thread's index is carried across the entry
      const int again = ops::bit_count(ops::lanes_below());
      phase<STAMP>(stamps, sites::kHead, true);
      fold_steps<LEVELS, SHARE, STAMP>(a, facts, again, warp_held(bars), warp_held(shared.slots),
                                       warp_held(shared.factors), warp_held(shared.blocks),
                                       warp_held(shared.ones), shared.image, shared.places, trip,
                                       state, stamps);
      phase<STAMP>(stamps, sites::kExit, true);
      //: the rows' leaves taken from the warp's table: none is carried across the slots
      const std::uint32_t last =
          static_cast<std::uint32_t>(ops::opaque(static_cast<int>(facts.call)));
      fold_exit<LEVELS, SHARE>(
          a,
          take_leaves<SHARE>(fold_leaves_at(ops::smem_addr(Smem::template get<Leaves>()), last),
                             again, last),
          facts.head, call_word::slice(last), again, trip, state);
    } else if (takes) {
      stub_consumer<WINDOW, STAMP>(a, here, here.split ? 0 : fold, !here.split || fold == 0, cta,
                                   lane, held(bars), held(shared.lists), room, stamps);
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
