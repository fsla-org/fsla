---
id: kernels/carry-supply
spec: A light supply of four warps holds the schedule: it ANDs the planning launch's range words a tile, compacts each (tile, window)'s live tokens, and issues every asynchronous copy; there is no gather pass.
applies-to:
  - "csrc/fsla/src/carry/**"
---
## What

A carry CTA makes everything it uses, on both sides -- its tiles' token lists, its value lines and its coefficients'
inputs -- from the bundle's planes and the planning launch's range words. THE SUPPLY does only the major loop's
bookkeeping: the range words ANDed a tile -- <a id="range-words"></a>a (tile, read head)'s words loaded straight into the supply warp's
registers a batch ahead of its list, never staged in shared memory --, the live tokens compacted into each (tile, window)'s list -- <a id="list-unit"></a>A (TILE, READ HEAD) OF A WINDOW IS THE LIST'S UNIT AND TWO UNITS ARE A BATCH: a level of a batch's work (the words' AND, the lanes' running counts, the tokens' stores) is one loop across its units, so no unit's chain waits behind the other's ([a loop a level](../../guides/ilp.md#a-loop-a-level)) -- and EVERY
ASYNCHRONOUS COPY, each step's operands landed in list order into ring slots: the value lines (the fold's B) and <a id="raw-bytes"></a>the RAW
routing bytes (both sides' A) and the write side's scales, staged once in shared memory, which the consumers' warps read and expand there
(a write slot's scales TOKEN-MAJOR -- a token's levels' scales side by side, 4, 8 or 16 bytes a token -- so a fold lane reads its two
tokens' in wide loads).
It builds no coefficient and holds no accumulator; no expanded coefficient touches shared memory. THE CONSUMERS HOLD NO
LIST STATE: each takes its slots in order, each slot's WORD beside its copies -- its listed count (the pads' places zero
bytes), its tile named both ways (its place among the box's tiles and its place in its ring's order), whether it is its tile's
last slot of the window and whether it ends the window. Its tokens' indices, 2 bytes each (the readout's readers, and what a fold slot's value lines are issued from),
are its region of its ring's token list. A TILE WITH NO LIVE TOKEN IN A WINDOW CLOSES NO SLOT
([execution tile](carry-execution-tile.md)): a tile's last slot is held until a later tile lists a token or the window
ends, so its word can say it ends the window, and a window in which no tile has a live token ends in one empty slot.

<a id="token-list"></a>A TOKEN IS STORED ONCE, in its ring's TOKEN LIST ([shared memory](carry.md#shared-memory)): the
list is REGIONS of a slot's tokens in the order the ring closes its slots, a tile's first token of a window starting a
region, and a region has a word -- its count, whether it is its tile's last, its tile -- written where its tokens are
listed and read where its slot is closed; a ring's slots and its regions go round in step, so a slot's taker finds its
tokens by counting its slots. A batch's units are listed, then every slot they make closable is closed: the
regions before the open tile's last, and at the window's end every region. A slot's close reads its region and nothing of
the list is moved or stored again. <a id="held-facts"></a>What a supply warp needs of the call and the plan -- its
side's tile's bits a level and its batch-head, packed, its slot's parts, its places -- is in its registers for the call,
formed once; a level's rows and scales at a window, its sizes and the planes under its tile are formed from them at a slot's
close, the cheapest to form again released at the supply's register line ([registers](../../guides/registers.md)).

<a id="value-loader"></a>THE SUPPLY'S FOUR WARPS: a warp a ring lists its ring's tokens and issues its slots' routing
lines and scales; the fourth, the VALUE LOADER, issues the fold rings' value lines. A ring's warp posts each slot it
closes (the slot's posted edge), the loader takes the rings in turn as their slots are posted, and a fold slot is full on
both warps' copies. The readout's ring has no value lines and no part of the loader.

ITS VALUE LINES: a tile's live tokens' value lines of the CTA's slice, fetched by token index straight into a ring slot by
asynchronous copies, a lane a 16-byte piece (8 lanes a line at a 64-channel share, 4 at 32), in list order; a line lands
whole, a row of the slot in the order the step's swizzle reads (128-byte at 64 channels, 64-byte at 32: a piece turns by its
row's address, so a write slot is whole 8-row groups of its value lines and the slots start on one); a token's line
is read at the caller's stride `d_v` ([true d_v](../interface/two-contracts.md#true-d-v)), and a piece past the head's
`d_v` is never copied, its zeros the slot's from the CTA's start.

THE TOKEN LIST'S STORES are the one store whose places the data picks: each lane stores a token of its mask word at the
token's rank, taken from the word's top, a trip four tokens of each of the batch's units, so at worst 16 lanes meet on a
bank. Blake accepts this conflict; its conflict-free forms cost more instructions. A lane with no token left in a trip
stores to its own dead place in the token list, a word a lane, so no list store is predicated: a predicated store
compiles to a branch and a join.

Its work on the card is issue (the lists' words, counts and stores, and each copy's address), the shared-memory port each copy's landing takes (the card's `shared.port` cost of its copy instruction, `cp.async.cg` or `cp.async.ca`), and the L2 and HBM bytes its copies read.

## Why

Blake (2026-12-09), on a slot's word: "the word names the tile both ways" ok.

Blake (2026-12-08), on the list's batch and the token stored once: "its about how to generically execute a DAG. if the
'loop step' has parts that depend on each other, they need to be in different loops. otherwise, they can share one";
"ok, so can we do the deep dag restructure, end to end?"; "and any other cleanup / waste we can remove, such as the double
store, the non held items, etc"; on the registers, "by default hold things, if you hit the line then start releasing the
least important / cheapest ones". (2026-12-09), on the fourth supply warp issuing the fold rings' value lines: "if this is
the distributed / shared load form thing, then yes".

Blake (2026-11-25): "if we can drop the gather that would be great. If it is actually possible to do the in cta scatter
loads for both sides it's ideal"; (2026-11-29) "Record your four design ideas as rulings", "ok"; (2026-11-26) "list as
built seems fine then right? the conflicts are minor, its not a lot of traffic, and a small portion of the window? ok,
fine".

Blake (2026-12-09), on stating each role's sub-core, streams and hand-off costs in the kernel's own spec: "accept".
