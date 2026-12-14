---
id: kernels/carry-supply
spec: A light supply of four warps holds the schedule: it ANDs the planning launch's range words a tile, compacts each (tile, window)'s live tokens, and issues every asynchronous copy; there is no gather pass.
applies-to:
  - "csrc/fsla/src/carry/**"
guide: docs/guides/carry-implementation.md
---
## What

A carry CTA makes everything it uses, on both sides -- its tiles' token lists, its value lines and its coefficients'
inputs -- from the bundle's planes and the planning launch's range words. THE SUPPLY does only the major loop's
bookkeeping: the range words ANDed a tile -- <a id="range-words"></a>loaded straight into the supply warp's registers, never staged in
shared memory --, the live tokens compacted into each (tile, window)'s list -- <a id="list-unit"></a>A (TILE, READ HEAD) OF A WINDOW IS
THE LIST'S UNIT, and the units a supply warp lists together are one loop a level of the list's work, so no unit's chain waits behind
another's ([a loop a level](../../guides/ilp.md#a-loop-a-level)) -- and EVERY ASYNCHRONOUS COPY, each step's operands landed in list
order into ring slots: the value lines (the fold's B) and <a id="raw-bytes"></a>the RAW routing bytes (both sides' A) and the write
side's scales, staged once in shared memory, which the consumers' warps read and expand there.
It builds no coefficient and holds no accumulator; no expanded coefficient touches shared memory. THE CONSUMERS HOLD NO
LIST STATE: each takes its slots in order, each slot's WORD beside its copies -- its listed count, its tile named both ways (its place
among the box's tiles and its place in its ring's order), whether it is its tile's last slot of the window and whether it ends the
window. A TILE WITH NO LIVE TOKEN IN A WINDOW CLOSES NO SLOT ([execution tile](carry-execution-tile.md)), and every window ends in a
slot whose word says so, an empty one where no tile of the window has a live token.

<a id="token-list"></a>A TOKEN IS STORED ONCE, in its ring's TOKEN LIST ([shared memory](carry.md#shared-memory)): a slot's tokens are a
region of it, written where they are listed and read where the slot is closed and by the slot's consumer (the readout's readers, the
tokens a fold slot's value lines are issued from); nothing of the list is moved or stored again. <a id="held-facts"></a>A supply warp
holds what it needs of the call and the plan in its registers for the call, formed once, and releases the cheapest to form again where
it meets its register line ([registers](../../guides/registers.md)).

<a id="value-loader"></a>THE SUPPLY'S FOUR WARPS. Each ring warp lists its tokens and issues the routing lines
and any scales. A fold ring's warp posts the slot to the fourth warp, the value loader. The loader takes the
fold rings in turn as their slots are posted. The ring warp may issue part of its slot's value lines.
The loader issues the rest. Each line has one writer. The slot becomes full when both warps' copies have
landed. The readout ring has no value lines and uses only its ring warp.

ITS VALUE LINES: a tile's live tokens' value lines of the CTA's slice, fetched by token index straight into a ring slot by
asynchronous copies, in list order, laid tensor-ready: a line lands whole, a row of the slot in the order the step's descriptor
reads it; a token's line is read at the caller's stride `d_v` ([true d_v](../interface/two-contracts.md#true-d-v)), and a piece past
the head's `d_v` is never copied, its zeros the slot's from the CTA's start.

THE TOKEN LIST'S STORES are the one store whose places the data picks, and they keep a bank conflict on purpose: at worst 16 lanes
meet on a bank. Blake accepts this conflict; its conflict-free forms cost more instructions.

Its work on the card is issue (the lists' words, counts and stores, and each copy's address), the shared-memory port each copy's landing takes (the card's `shared.port` cost of its copy instruction, `cp.async.cg` or `cp.async.ca`), and the L2 and HBM bytes its copies read.
The supply as built is the code's ([as built](../../guides/carry-implementation.md#supply)).

## Why

Blake (2026-12-13), on allowing the fold ring warps to share value copies with the fourth warp: "1 is ok".

Blake (2026-12-09), on a slot's word: "the word names the tile both ways" ok.

Blake (2026-12-08), on the list's batch and the token stored once: "its about how to generically execute a DAG. if the
'loop step' has parts that depend on each other, they need to be in different loops. otherwise, they can share one";
"ok, so can we do the deep dag restructure, end to end?"; "and any other cleanup / waste we can remove, such as the double
store, the non held items, etc"; on the registers, "by default hold things, if you hit the line then start releasing the
least important / cheapest ones"; on the range words loaded straight into registers, the staged words no tenant of the
shared memory: "ok". (2026-12-09), on the fourth supply warp issuing the fold rings' value lines: "if this is
the distributed / shared load form thing, then yes".

Blake (2026-11-25): "if we can drop the gather that would be great. If it is actually possible to do the in cta scatter
loads for both sides it's ideal"; (2026-11-29) "Record your four design ideas as rulings", "ok"; (2026-11-26) "list as
built seems fine then right? the conflicts are minor, its not a lot of traffic, and a small portion of the window? ok,
fine".

Blake (2026-12-01), on the values: "the values are supposed to be laid out by supply tensor ready".

Blake (2026-12-09), on stating each role's sub-core, streams and hand-off costs in the kernel's own spec: "accept".
