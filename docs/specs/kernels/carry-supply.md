---
id: kernels/carry-supply
spec: A light supply of four warps holds the schedule: it ANDs the planning launch's range words a tile, compacts each (tile, window)'s live tokens, and issues the folds' asynchronous copies; the readout issues its own from the supply's list; there is no gather pass.
applies-to:
  - "csrc/fsla/src/carry/**"
---
## What

A carry CTA makes everything it uses, on both sides -- its tiles' token lists, its value lines and its coefficients'
inputs -- from the bundle's planes and the planning launch's range words. THE SUPPLY does only the major loop's
bookkeeping: the range words ANDed a tile -- <a id="range-words"></a>a (tile, read head)'s words loaded straight into the supply warp's
registers a unit ahead of its list, never staged in shared memory --, the live tokens compacted into each (tile, window)'s list -- <a id="list-unit"></a>ONE READ HEAD'S LIST AT A TIME, so a list buffer is a window's tokens whatever the call's read heads ([shared memory](carry.md#shared-memory)) -- and THE FOLDS'
ASYNCHRONOUS COPIES, each step's operands landed in list order into ring slots: the value lines (the fold's B) and <a id="raw-bytes"></a>the write side's RAW
routing bytes (the fold's A) and its scales, staged once in shared memory, which the folds' warps read and expand there. <a id="readout-lists"></a>THE READOUT'S RING CARRIES ITS LISTS
AND WORDS ALONE: the readout issues its own routing loads from its slots' listed readers ([readout](carry-readout.md#own-loads)), and the supply's warps share the folds' loads.
It builds no coefficient and holds no accumulator; no expanded coefficient touches shared memory. THE CONSUMERS HOLD NO
LIST STATE: each takes its slots in order, each slot's WORD beside its copies -- its listed count (the pads' places zero
bytes), its tile's place among the ring's tiles, whether it is its tile's last slot of the window and whether it ends the
window; the readout's slot also carries its readers' token indices, 2 bytes each. A TILE WITH NO LIVE TOKEN IN A WINDOW
CLOSES NO SLOT ([execution tile](carry-execution-tile.md)): a tile's last slot is held until the ring's next slot closes
or the window ends, so its word can say it ends the window, and a window in which no tile has a live token ends in one
empty slot.

ITS VALUE LINES: a tile's live tokens' value lines of the CTA's slice, fetched by token index straight into a ring slot by
asynchronous copies, a lane a 16-byte piece (8 lanes a line at a 64-channel share, 4 at 32), in list order; a line lands
whole, a row of the slot in the order the step's swizzle reads (128-byte at 64 channels, 64-byte at 32); a token's line
is read at the caller's stride `d_v` ([true d_v](../interface/two-contracts.md#true-d-v)), and a piece past the head's
`d_v` is never copied, its zeros the slot's from the CTA's start.

THE TOKEN LIST'S STORES are the one store whose places the data picks: each lane stores a token of its mask word at the
token's rank, a trip four tokens of the fullest word, so at worst 16 lanes meet on a bank. Blake accepts this conflict; its
conflict-free forms cost more instructions. A lane with no token left in a trip stores to its own dead place in the list buffer, a word a
lane, so no list store is predicated: a predicated store compiles to a branch and a join.

## Why

Blake (2026-12-08), on who loads for the readout: "readout already needs to load the lists for its write back, so its not unreasoanble it just loads
for itself, and the supply doesnt load for it, only for fold in a distributed manner"; "i think its worth trying this form".

Blake (2026-11-25): "if we can drop the gather that would be great. If it is actually possible to do the in cta scatter
loads for both sides it's ideal"; (2026-11-29) "Record your four design ideas as rulings", "ok"; (2026-11-26) "list as
built seems fine then right? the conflicts are minor, its not a lot of traffic, and a small portion of the window? ok,
fine".
