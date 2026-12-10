---
id: kernels/carry
spec: The carry computes the inter-window term: per window, the readout of the state as of the window's start, then the fold of the window's writes, a CTA owning a box of leaves of one batch-head for the whole call.
applies-to:
  - "csrc/fsla/src/carry/**"
  - "fsla/ops/carry.py"
  - "csrc/fsla/src/common/plan/carry_work.h"
---
## What

A window at a time, global to every CTA: THE READOUT of the state as of the window's start by the window's readers into
`num` and `den`, then THE FOLD of the window's writes into the state. There are NO GROUPS: no side has a group size, a
leaf group, a set or a least set; a CTA owns a BOX and each side executes it by its own execution tile
([execution tile](carry-execution-tile.md)). Each side has its own loop order over the levels, by its own densities: the
fold's by the write side's, the readout's by the read side's, and the image a fold publishes is laid in the readout's.

<a id="launch-shape"></a>THE LAUNCH SHAPE: one CTA a multiprocessor, a CTA a (box, slice of the head's channels, batch-head: [channel share](carry-carve.md#channel-share)), its registers the multiprocessor's whole file:
two FOLD warpgroups each holding half the box's fp32 state in its accumulators for the call; one READOUT warpgroup over
both halves' images; a light SUPPLY of four warps ([supply](carry-supply.md)). Each role's warps are one aligned group of four -- the folds' warps 0 to 7, the readout's 8 to 11, the supply's 12 to 15 -- so each sub-core, a warp's index mod 4 (warpline's `issue.placed`), holds a warp of each fold warpgroup, one of the readout and one of the supply, and the four roles share its issue and its pipes. A warpgroup's registers are set once, at
its role's head: <a id="register-split"></a>184 a thread for each fold, 80 for the readout and 64 for the supply at either
channel share (at 32 channels the readout's sums are half as many and a fold's den's twice, its blocks': the readout's line is its
set-up's and its factors' at three and four levels, the same at both shares), adjustable if needed, the folds' accumulators set aside before anything else of a fold is
written, so that every other component is built against what is left. <a id="register-budget"></a>THE REGISTER BUDGET A
PHASE, a thread's peak live against its role's line, the line being the split: a FOLD holds the box's state for the call
(128 accumulators, and the den's: its step's 4 a block at the 64-channel share, 16, and a row's sum's 2 a block at 32, 16), two A
fragments (8), its own places for the call (4: its line of a step's batch load, its two tokens' lines, where it puts their factors
and where it loads its step's four), its two rows' leaf bits (2), the slot's control (about 12) and the expansion's temporaries; its ENTRY loads and its EXIT stores A LEAF ROW A BLOCK OF ITS OWN -- a thread's own fragment of the row
straight between the state's plane and its accumulators, a loop of one trip the compiler cannot see through, so a row's words are
accumulators (or stored) before the next row's are formed ([a block bounds the schedule](../../guides/ilp.md#a-block-bounds-the-schedule)) --
a row's two plane addresses its only ones, and the call's and the warp's facts the warp's across both. The READOUT's is stated with its graph ([readout](carry-readout.md#readout-graph)). The
SUPPLY holds its ring's counts and words, its form's step a constant (a uniform switch on the folds' share) and the
batch's products formed at a slot's close. No shipped arm keeps a spill or a stack frame
(`//:ratchet_gate_gaps`' `shipped_arm_keeps_local_memory`); an arm that cannot yet is declared beside the kernel with the
phase that passes its line (its `kernel_checks`' allowances, csrc/fsla/src/carry/BUILD.bazel). Where a call has more CTAs than the card has multiprocessors they run in waves, the carve pricing the
tail; carry CTAs meet only at the output's adds. A CTA loads its box from the state's plane at entry and stores what it
wrote at exit; where the state is under the folds' accumulators' leaves (a box of 256 leaves, a fold tile under a block's 64) the
blocks and rows it does not fill load, step and store nothing. The window is the card's, global to every CTA.

<a id="fold-graph"></a>A FOLD'S SLOT, ITS GRAPH: the slot landed (its full edge); its word read, one load, its facts one value the warp
shares (its tile both ways, its steps -- its listed tokens' sixteens --, whether it ends the window); a block of the slot's tile
placed BY ONE LOAD of its row of the warp's BLOCKS' TABLE -- where, in a slot of the block's tile, the warp's rows' lines are, the
batch level's and each other level's, written once a call by the warp's lanes, a lane a block; the ring's places (its first slot
and edges, a slot's size, its word's and scales' places) are the warp's for the call, so a slot derives nothing from the call's facts; THE BLOCK'S TOKENS' FACTORS, formed once a (slot,
block) by the warp's lanes, two neighbouring tokens a lane -- their scales, token-major, one load at depth 1 and 2 and a token a
load at 3 and 4, and a byte a token a level the warp's rows share -- and put in the warp's table ([expansion](#expansion-form));
a step's loads -- its rows' bytes on the batch level, ONE BATCH LOAD the warp
([batch loads](../../rules/kernels/batch-loads.md)), and its four tokens' factors, one load --; its products and packed words;
the step issued, and beside it THE DEN'S STEP, the same words on a block of ones (at the 32-channel share the rows' sums of the
step's rounded words, under the step: [den](carry-readout.md#den)); the block's stage closed (a step left open across the blocks' branches or the
slots' loop is one the assembler serializes); the slot released behind its last step. A step past the slot's tokens is not
issued. Two steps of a block are in flight, their operand words two buffers; nothing of the next slot is staged ahead: its
loads' registers are not the fold's to hold at its line. A FOLD SLOT'S STREAMS: its batch load and its factors' loads take the shared-memory port, its permutes, fused multiply-adds and packs take issue, its steps and den steps the tensor pipe, and the publish's matrix stores the shared-memory port again ([the carve's streams](carry-carve.md#cost-model)).

<a id="fold-rows"></a>A FOLD WARP'S ROWS RUN ALONG ONE LEVEL, its tile's BATCH LEVEL
([execution tile](carry-execution-tile.md#batch-level)): a warp's 16 rows of a block are 16 digits of it -- a line of a token's
bytes -- and every other level's digit is one a warp. A thread's two rows are the two digits its step's batch load hands it,
`2 (lane / 4)` and the next of the line, so the transposed load's word a pair of tokens holds its four coefficients' bytes; a
tile's place counts the batch level's digits lowest, the other levels' above them. A thread whose rows are no leaf of its tile (a
tile under a block's 64 leaves) holds no state.

<a id="image-publish"></a>THE IMAGE'S PUBLISH, ITS GRAPH, a fold warp at a window's start: the readout's read of the window before
waited (the image's READ edge; the first window waits nothing); each block of its accumulators it fills narrowed to bf16, a pack
a channel pair, and stored by MATRIX STORES, four matrices a store (its accumulator rows 0-7 and 8-15 by two 8-channel pieces:
four stores a block at the 64-channel share, two at 32), a lane the address of an accumulator row's piece, and the block's den
by one store of two matrices more; the stores fenced and
the image's READY edge arrived, every lane of both folds' warps. Two stores are a block of the schedule, so eight packed words are
the publish's registers at the fold's line. A leaf's place in the image is its block's plus its accumulator row's, so a fold warp
keeps a small table written once a call, a block's place and each of its 16 accumulator rows', and a publish forms no place. A row
that is no leaf of its tile is stored at a place of its own past the box's leaves.

<a id="image-layout"></a>THE IMAGE'S LAYOUT is derived from its writers and its reader. ITS READER is a readout step, B through
the step's descriptor in the unswizzled rows form: a RUN is a step's 16 rows, a row a leaf's channels of the share in bf16, an
8-channel piece a 16-byte line, a piece's 8 rows 8 lines running, a row's pieces 128 bytes apart, rows 8-15 after rows 0-7 at
the descriptor's stride. A ROW'S LAST PIECE IS ITS DEN'S, the den step's 8 columns ([den](carry-readout.md#den)), read as the
readout step's last 8 columns at the run's same strides. The image is in the READOUT'S order: a leaf's place is its read tile among the box's, then its place in
the tile with the read tile's batch level's digits lowest; a run is 16 places, and in its run a place's row is the K column the
readout's batch load hands its digit -- a reader's line's byte `4 t + j` is the step's column `2 t + (j & 1) + 8 (j >> 1)`. ITS
WRITERS are the folds' matrix stores, each 8 accumulator rows' one piece: 8 lines, which are one wavefront where they are 8 bank
groups and as many wavefronts as rows share a group otherwise. Those 8 rows are the even or the odd digits of a fold warp's line on
the FOLD'S batch level, so they differ in that digit's bits 1 to 3 alone. So (1) rows 8-15 start ONE LINE past rows 0-7's pieces,
and (2) a run is SKEWED by those three bits where they lie above a run in the image's order (the two sides' batch levels differ),
up to 7 lines, a run's bytes holding its skew's room. Where the bits lie inside a run (the two batch levels are one) the rows' own
columns and (1) make the 8 groups; where they lie above it, the skew does. THE ACCESS TABLE: a fold's matrix store, 32 lanes, 4
matrices, each 8 rows of 16 bytes on 8 bank groups, 4 wavefronts a store, 512 bytes; its den's store, 2 matrices the same way, 2
wavefronts, 256 bytes; the readout's steps read it through the tensor pipe's descriptor, no shared-memory port's wavefront. A tile under a block's 64 leaves, whose rows are partly no leaf's, is
not held to the 8 groups: its cost is its own.

A WINDOW: (1) each fold warpgroup publishes its half of the state as of the window's start, bf16, in the readout's loop
order, behind the readout's read of the window before (the IMAGE, the readout's B); (2) the readout takes a read tile at
a time ([readout](carry-readout.md)); (3) the fold takes a fold tile at a time, its slots in order as the supply lands
them, the next step's coefficients expanded into the second A buffer while this step runs, the steps on the slot's value
lines into the box's accumulators. A slot is a tenant the copies write and the steps read: its completion edge is its
barrier and its release edge the step's commit that last reads it. <a id="ring-depth"></a>A ring's depth is the stages its
named tile holds of what the CTA's budget leaves after the image and the tables, never a literal
([pipelines](../../rules/kernels/pipelines.md#depth)). <a id="rings"></a>THE RINGS ARE A RING A CONSUMER, a supply warp each: the readout's one ring
always; the folds' two rings where the fold tile is one M block (the warpgroups alternate the tiles), one ring both warpgroups read
where it is two M blocks or more (the same list and value lines, landed once) -- a uniform switch a call on the plan's tile.
<a id="shared-memory"></a>THE CTA'S SHARED MEMORY: the launch reserves the card's whole budget a CTA, and the kernel lays it out. Every
tenant but the rings is a named tile of a fixed size the arm decides (its levels, its channel share, the window) at a constant offset:

| tenant | writer | reader | size |
|---|---|---|---|
| the barriers | the entry | every role | a full and an empty edge a slot, a posted edge a fold ring's slot ([value loader](carry-supply.md#value-loader)), and the image's ready and read edges ([publish](#image-publish)) |
| the image | the folds | the readout | a run a 16 leaves of the leaf budget at the channel share ([layout](#image-layout)): its den's piece in each row: 32 runs of 2,432 bytes at the 64-channel share (77,824), 64 of 1,408 at 32 (90,112), and a guard each side (a narrow read tile's steps read past its run: [graph](carry-readout.md#readout-graph)) |
| the image's places | a fold warp, once a call | the same warp | a table a fold warp, a block's place and its 16 accumulator rows' ([publish](#image-publish)): 768 bytes |
| the readout's places | a readout warp, once a call | the same warp | a table a readout warp: a K-step's row of four words -- its place from its tile's first, and where its readers' line and its combination's factors are -- (128 rows, and four past them, which a chunk loads ahead of its count and never steps), a tile's place and first digits (64 rows of 8 bytes), and its three words of four for the call -- the tile's shape a level, its ring's places, its output's line ([graph](carry-readout.md#readout-graph)): 2,672 bytes a warp, 10,688 |
| the readers' factors | a readout warp | the same warp | a table a readout warp, two combinations' 16 readers' factors in fp32 ([graph](carry-readout.md#readout-graph)): 512 bytes |
| the rings' tables | one warp at the entry | the supply | a row a tile of a ring |
| the folds' factors | a fold warp | the same warp | a table a fold warp, its slot's 64 tokens' factors in fp32 ([expansion](#expansion-form)), and a table of zeros: 2,304 bytes |
| the folds' blocks | a fold warp, once a call | the same warp | a table a fold warp, a 16-byte row a block of its accumulators ([graph](#fold-graph)): 1,024 bytes |
| the folds' leaves | a fold warp, at its head | the same warp, at its entry and its exit | a table a fold warp, a block's first leaf and each lane's two rows' leaves, so nothing of them is held across the slots ([registers](../../guides/registers.md)): 288 bytes a warp, 2,304 |
| the den's ones | the entry | the folds' den steps | a block of bf16 ones, the den step's B ([den](carry-readout.md#den)): 512 bytes |
| the token lists | the supply | the supply, the readout | one a ring ([token list](carry-supply.md#token-list)): 64 regions of a slot's tokens, 2 bytes a token -- FIXED by what may be listed and not released: a ring's sixteen slots, a tile's held region and a batch's two units' window of tokens and started region each, to a power of two --, a word a region, and a line of dead places, a word a lane, where a store that is switched off goes (no list store is predicated) |

AN EDGE'S COST on the card is the `handoff` measure of the operations it is made of in warpline's card: an arrival (`mbarrier.arrive`), a wait that succeeds at once (`mbarrier.try_wait`, `mbarrier.test_wait`) and a copy's landing (`cp.async.landed`).

THE RINGS' SLOTS TAKE THE REMAINDER, one declared run-time tile: a slot's size is the plan's (its value lines, a routing plane for each 16
digits of its side's tile on a level, its scales, its word), and a ring holds as many slots as fit, up to its barriers' sixteen. A plan
whose slots leave a ring ONE slot is served: the ring works without overlap, and the planning launch prices that, so it is taken only where
nothing deeper fits. No role needs two slots of one ring at once: a role takes its next slot where it is ready and never waits for it while
holding another. <a id="self-pipelined"></a>THE TWO FOLD WARPGROUPS DO NOT TAKE TURNS on the
tensor pipe: each warp pipelines itself, its next operands preloaded while its steps run.

<a id="budget"></a>THE INSTRUCTION COUNTS are each component's SASS instructions in each arm's kernel by warpline's classes, read from the shipped
build, and who runs each line how often ([floors](../../guides/floors.md#how-work-becomes-a-floor)). <a id="the-stamps"></a>THE STAMPS (docs/specs/measurement/stamps.md): in the stamped
variant each warp stamps the CTA's prologue, its role's phase (`fold`, `read`, `supply`) after the plan is read and, inside the phase, in the call's
middle eight windows (a record of every window is too heavy to store), a window at a time, its regions, waits and arrivals: a fold's setup, entry
and exit, its wait at the image read, its publish, and a slot's wait at its full barrier and the slot; the readout's wait at the image ready, and a
slot's wait, the slot and its adds; a supply warp's waits at its slots' empty barriers (its consumer's releases), its waits for its copies (every
copy it committed: the next range words and the slots' copies before them), and a slot's close and its hand-over. The cursor is parked in the
tables' slack across the role's body and each group of stamps takes it back and parks it again (the probe, in its stamps header), so the cursor holds no
register at the folds' 184; a group the row has no room for is not stamped, the launch's end kept. The shipped build compiles no probe call
(`FSLA_CARRY_STAMP`): even a call that does nothing moves ptxas's allocation. The sites, names and barriers are its stamps header's.

<a id="platform-features"></a>THE PLATFORM'S STANDARD FEATURES are design lines, each priced in the work function: waits for fewer
groups (a wait_group of N above 0) so the next work overlaps the steps in flight; programmatic dependent launch
across a call's chain of kernels. The copies carry no L2 policy: evict-first on a window's lines was measured to
re-fetch from HBM the lines the window's later CTAs share.

<a id="target"></a>THE TARGET is this design's hardware floor with every unit perfectly overlapped -- the shared-memory pipe, the issue
slots, the output's adds, the tensor pipe -- read from the floor at the run's clock; the climb removes what keeps the
units from overlapping, never changes the design to go under it. On the H100, on
`carry-alt-k4-256x256-T65536-s6276`, the whole carry at 260 to 280 microseconds is accepted.

<a id="expansion-form"></a>THE EXPANSION AS BUILT is one form at every depth. A WRITE COEFFICIENT is its row's byte on the batch level
times its token's FACTOR: `2^23 +` the byte as one float's bits by one byte permute of the batch-loaded word, times the factor
by one fused multiply-add, narrowed to bf16 a pair of tokens a pack -- no scalar load and no integer multiply in a step. A
token's factor, for a warp's rows of a block, is its scales' product times the DIGITS' UNIT `255^-D` (the rows unit-max, a
digit `1 / 255` of its row's scale, [operands](../interface/operands.md); the host forms it to the call's depth, rounded
to fp32 once) times its bytes on the levels the warp's rows share -- two multiplied as integers (under 2^16, so `2^23 +` them
is one float's bits) and taken by one fused multiply-add, a third multiplied in as a float. THE FACTORS ARE FORMED ONCE A
(SLOT, BLOCK) AND PASS THROUGH SHARED MEMORY: a lane forms two neighbouring tokens', so the warp's 32 lanes form the slot's 64
in one pass, and stores them in its warp's table in the order a step's thread loads its four in one load. A factor is no
coefficient: no expanded coefficient touches shared memory. A thread whose rows are no leaf of its tile loads its factors from
a table of zeros, so its words are zeros with no mask and no branch. A reader's factor is the unit alone, the reader factor
left out ([scales](carry-readout.md#scales)). So every write coefficient, the state, its mass and the image are in the
operands' units, the units the entry's state is loaded in, and `num` and `den` are in them over the reader factor.

FREE AXES, answered in the kernel by measurement: the reuse of a partial product of the levels a readout k-step's leaves
share; whether a readout warp's adds overlap its next block's steps; the memory path's budget shared by the
value lines', bytes' and scales' copies and the output's adds; which CTAs run together. Reader lists written once a head
by another kernel are no fallback the build may take: that is Blake's to decide.
<a id="expansion-by-depth"></a>The coefficients' expansion at depth 3 and 4 is a free axis inside the
generic-with-depth form (a uniform switch on the depth into code computing the same thing); a D = 2 expansion apart from
the generic one is kept only where it is meaningfully better, to justify its upkeep.

<a id="oracle-rule"></a>THE ORACLE'S RULE, derived from the arithmetic as built, not measured, and ruled
(`tests/oracle/tolerances.py`'s `CARRY_NUM`, `CARRY_DEN` and `CARRY_STATE`). Each output, against the fp64 inter term on the
bundle's own dequantized operands, is off by at most a share of its OPERAND MAGNITUDE: the same inter term on `|v|` and the
entry's `|S|` (`tests/oracle/cells.py`'s `carry_rule_cells`), every weight being a nonnegative product of levels. In
units of `u = 2^-24`, one fp32 rounding, and `2^-8`, one bf16 round to nearest, at depth `D` up to 4:

- A COEFFICIENT, either side, is bytes (exact) times an fp32 factor, narrowed to bf16 once. A writer's is its batch
  level's byte times its token's factor by one fused multiply-add (one rounding), the factor its scales' product (`D - 1`
  roundings) times the digits' unit (itself rounded once: two more) times its other levels' bytes (two as an integer
  product by one fused multiply-add, one; a third multiplied in, one more): `D + 4` at most. A reader's is its batch level's byte times its FACTOR by one fused multiply-add, the factor the digits' unit times its other
  levels' bytes (two as an integer product by one fused multiply-add, a third multiplied in): four roundings at most. Either is within
  `2^-8 + 20 u` of the reference's product of levels (each level `byte / 255 x scale` in fp32, two roundings; a reader's over the reader
  factor, the comparison's fp32 product of it, `D - 1`, counted in the `20 u`). A value is bf16 and a tensor step's
  products are exact.
- THE FOLD: the entry loads exactly (an s24 mantissa times a power of two). A step takes 16 of a (tile, window)'s listed
  tokens, the supply compacting 64 a slot, so an accumulator takes at most `W / 16` steps a window, `T / 16` a call; each
  leaves it within one unit in the last place (`2^-23`, a truncation) of its running magnitude. A leaf-channel of the
  state is within `2^-8 + 20 u + (T / 16) 2^-23` of its magnitude, and the mass (the den step's sum of the same bf16
  coefficients, a step leaving it within one unit in the last place as a value's; at the 32-channel share their fp32 sum, four
  adds a step and two across the row's threads) within `2^-8 + 20 u + (T / 16) 2^-23`.
- THE IMAGE and the den plane round it to bf16 once: `2^-8`.
- THE READOUT: the read coefficient (`2^-8 + 20 u`), then a step per 16 of a read tile's leaves and one fp32 add a tile
  at the output line, at most `N / 16` of each over the state's `N` leaves, every box's: `(N / 16) 3 u`.

So `num` and `den` take three bf16 roundings and their sums, `3 2^-8 + 60 u + (T / 16) 2^-23 + (N / 16) 3 u` and the
products' second order (under `2^-14`): under `2^-6` (`CARRY_MAGNITUDE`) of their magnitudes for `T <= 2^18` tokens and
`N <= 2^16` leaves. The exit state takes one bf16 rounding and the fold's sums, `2^-8 + 24 u + (T / 16) 2^-23`: under
`2^-7` (`CARRY_STATE_MAGNITUDE`) of its magnitude for `T <= 2^18`. Its store rounds each leaf-channel once at the group's
exponent from the fp32 group maximum, within the oracle state's s24 quantum `q` (the kernel's quantum is at most `2 q`
where the maximum crosses a power of two), charged `2 q` as the decode's state is; the mass is stored fp32. The prefill
hands back this state, so its rule's share is the same. ASSUMED, and what the device margins (`--oracle-margins`) test: a
tensor step sums its 16 exact products and its accumulator within one unit of the fp32 result.

## Why

Blake (2026-11-29): "we need to drop the concept of groups"; "ideally that is handled by each warp pipelining itself and
preloading it snext operand instead o actual ping pong"; (2026-11-25) "Obviously each side has its own loop order. That's
why publish has to order the smem state in a different orientation than the registers"; (2026-11-15) "we want to hit the
floor of the current design's hardware when perfectly overlapped, as close as possible"; (2026-11-23) "if we run into
that you need to stop nad let me know before doing it".

Blake (2026-12-07), on the rings: "i think the important thing is the supply does not bind and the fold and readout groups are not blocked";
asked "Does one ring per consumer, with a supply warp each, match how you picture it?": "yes". (2026-12-08), on the shared memory: "the compile
time memory thing is just about compile time allocation, that doesnt mean you cant runtime address in that allocaitron"; "ok so basically the
slots take the remainder of memory and at runtime we fit as much as we can into them"; on a ring of one slot, "if literally nothing fits except
those that have one we should support it". On the range words loaded straight into registers, the staged
words no tenant of the shared memory: "ok".

Blake (2026-11-22): "many of the featurers you list i feel we plan to use or absolutely should be using, like wait group N, l2
management, Programmatic dependent launch"; (2026-11-25) "Should we pre allocate the accumulator registers before
writing anything else so we know what we are working with"; (2026-12-02) on the register split, "thats ok, we can
adjust if needed"; on the expansion, "i dont mind D > 2 having a different expansion algorithm as long as the D=2 is
actually better than the generic one in a meaningful way to justify the maintenance overhead"; (2026-12-02) on the
oracle's rule, derived values taken as ruled: "just take my preapproval here, ill ask about them later if i care".

Blake (2026-12-09), on the fold's step: "why cant they be laid out to be friendly, so we can ldmatrix / batch load?"; "shouldnt it be
standard that using scattered individual loads is a red flag"; on the batch load with a thread's rows two neighbouring digits, the
tokens' factors formed once a slot through shared memory and a fold tile holding 16 digits of one level: "your plan looks good, go
do it"; on the target, "i would accept whole carry at 260 to 280".

Blake (2026-12-09), on the fold's slot as a graph (the word one load, the scales token-major, the mass under the step, the den
the fragment sum, the state's load and store kept): "all lgtm plus other stff you said".

Blake (2026-12-09), on stating each role's sub-core, streams and hand-off costs in the kernel's own spec: "accept".
