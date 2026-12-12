---
id: kernels/carry
spec: The carry computes the inter-window term: per window, the readout of the state as of the window's start, then the fold of the window's writes, a CTA owning a box of leaves of one batch-head for the whole call.
applies-to:
  - "csrc/fsla/src/carry/**"
  - "fsla/ops/carry.py"
  - "csrc/fsla/src/common/plan/carry_work.h"
guide: docs/guides/carry-implementation.md
---
## What

A window at a time, global to every CTA: THE READOUT of the state as of the window's start by the window's readers into
`num` and `den`, then THE FOLD of the window's writes into the state. There are NO GROUPS: no side has a group size, a
leaf group, a set or a least set; a CTA owns a BOX and each side executes it by its own execution tile
([execution tile](carry-execution-tile.md)). Each side has its own loop order over the levels, by its own densities: the
fold's by the write side's, the readout's by the read side's, and the image a fold publishes is laid in the readout's.

<a id="roles"></a>THREE ROLES, and every other part of the kernel serves them, under the kernel rules every kernel keeps (shared-memory
layouts, pipelining, branching, compiled specialization):

1. THE SUPPLY, four warps: takes in the per-level range words, makes the token lists and issues the asynchronous copies the
   consumers' warps step on ([supply](carry-supply.md)).
2. THE FOLD, eight warps: takes the slots the supply lands, expands its coefficients in registers, never touches the values,
   issues its tensor steps straight into the state it holds in its accumulators, and publishes the state into shared memory
   for the readout, fast ([image](#image-publish)).
3. THE READOUT, four warps: takes the slots the supply lands, expands its readers' coefficients in registers, steps them
   straight on the published state and issues its reductions straight from its accumulators into L2 and HBM
   ([readout](carry-readout.md)).

<a id="launch-shape"></a>THE LAUNCH SHAPE: one CTA a multiprocessor, a CTA a (box, slice of the head's channels, batch-head: [channel share](carry-carve.md#channel-share)), its registers the multiprocessor's whole file:
two FOLD warpgroups each holding half the box's fp32 state in its accumulators for the call; one READOUT warpgroup over
both halves' images; a light SUPPLY of four warps. Each role's warps are one aligned group of four -- the folds' warps 0 to 7, the readout's 8 to 11, the supply's 12 to 15 -- so each sub-core, a warp's index mod 4 (warpline's `issue.placed`), holds a warp of each fold warpgroup, one of the readout and one of the supply, and the four roles share its issue and its pipes. A warpgroup's registers are set once, at
its role's head: <a id="register-split"></a>184 a thread for each fold, 80 for the readout and 64 for the supply at either
channel share, adjustable if needed, the folds' accumulators set aside before anything else of a fold is
written, so that every other component is built against what is left. <a id="register-budget"></a>THE REGISTER BUDGET IS A
PHASE'S, a thread's peak live against its role's line, the line being the split ([registers](../../rules/kernels/registers.md)): a
FOLD holds the box's state in its accumulators for the call, and what else each role's line holds is the code's
([as built](../../guides/carry-implementation.md#registers)). Where a call has more CTAs than the card has multiprocessors they run in waves, the carve pricing the
tail; carry CTAs meet only at the output's adds. A CTA loads its box from the state's plane at entry and stores what it
wrote at exit. The window is the card's, global to every CTA.

<a id="fold-graph"></a>A FOLD'S SLOT, ITS EDGES: the slot landed (its full edge); its coefficients expanded in the fold warp's registers
from the slot's staged bytes and scales ([expansion](#expansion-form)); its steps issued on the slot's value lines into the box's
accumulators, and beside them the den's ([den](carry-readout.md#den)); the slot released behind its last step (its empty edge). A
FOLD SLOT'S STREAMS: its loads of the slot's bytes and factors take the shared-memory port, its expansion takes issue, its steps
the tensor pipe, and the publish's stores the shared-memory port again ([the carve's streams](carry-carve.md#cost-model)).

<a id="image-publish"></a>THE IMAGE'S PUBLISH, ITS EDGES, a fold warp at a window's start: the readout's read of the window before
waited (the image's READ edge; the first window waits nothing); its accumulators narrowed to bf16 and stored into the image, each
row with its den; the stores fenced and the image's READY edge arrived, every lane of both folds' warps.

<a id="image-layout"></a>THE IMAGE'S LAYOUT is derived from its writers and its reader ([memory layout](../../rules/kernels/memory-layout.md)):
ITS READER is a readout step, which reads it as B through the step's descriptor; a row is a leaf's channels of the share in bf16,
and a row's last piece is its den's ([den](carry-readout.md#den)). The image is in the READOUT'S order: a leaf's place is its read
tile among the box's, then its place in the tile. ITS WRITERS are the folds' stores, conflict-free by construction where a fold
tile is a block's 64 leaves; a tile under a block's 64, whose rows are partly no leaf's, is not held to it and its cost is its own.
How the rows are placed and why it is conflict-free is the code's ([as built](../../guides/carry-implementation.md#image-layout)).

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
tenant but the rings is a named tile of a fixed size the arm decides (its levels, its channel share, the window) at a constant
offset: the barriers (a full and an empty edge a slot, a posted edge a fold ring's slot ([value loader](carry-supply.md#value-loader)),
and the image's ready and read edges ([publish](#image-publish))), the image ([layout](#image-layout)), the token lists, one a ring
([token list](carry-supply.md#token-list)), and each role's own tables ([as built](../../guides/carry-implementation.md#shared-memory)).

AN EDGE'S COST on the card is the `handoff` measure of the operations it is made of in warpline's card: an arrival (`mbarrier.arrive`), a wait that succeeds at once (`mbarrier.try_wait`, `mbarrier.test_wait`) and a copy's landing (`cp.async.landed`).

THE RINGS' SLOTS TAKE THE REMAINDER, one declared run-time tile: a slot's size is the plan's (its value lines, its routing bytes,
its scales, its word), and a ring holds as many slots as fit. A plan
whose slots leave a ring ONE slot is served: the ring works without overlap, and the planning launch prices that, so it is taken only where
nothing deeper fits. No role needs two slots of one ring at once: a role takes its next slot where it is ready and never waits for it while
holding another. <a id="self-pipelined"></a>THE TWO FOLD WARPGROUPS DO NOT TAKE TURNS on the
tensor pipe: each warp pipelines itself, its next operands preloaded while its steps run.

<a id="the-stamps"></a>THE STAMPS (docs/specs/measurement/stamps.md): in the stamped
variant each warp stamps the CTA's prologue, its role's phase (`fold`, `read`, `supply`) after the plan is read and, inside the phase, in the call's
middle windows (a record of every window is too heavy to store), a window at a time, its regions, waits and arrivals: a fold's setup, entry
and exit, its wait at the image read, its publish, and a slot's wait at its full barrier and the slot; the readout's wait at the image ready, and a
slot's wait, the slot and its adds; a supply warp's waits at its slots' empty barriers (its consumer's releases), its waits for its copies,
and a slot's close and its hand-over. The sites, names and barriers are its stamps header's.

<a id="platform-features"></a>THE PLATFORM'S STANDARD FEATURES are design lines, each priced in the work function: waits for fewer
groups (a wait_group of N above 0) so the next work overlaps the steps in flight; programmatic dependent launch
across a call's chain of kernels. The copies carry no L2 policy: evict-first on a window's lines was measured to
re-fetch from HBM the lines the window's later CTAs share.

<a id="target"></a>THE TARGET is this design's hardware floor with every unit perfectly overlapped -- the shared-memory pipe, the issue
slots, the output's adds, the tensor pipe -- read from the floor at the run's clock; the climb removes what keeps the
units from overlapping, never changes the design to go under it. On the H100, on
`carry-alt-k4-256x256-T65536-s6276`, the whole carry at 260 to 280 microseconds is accepted.

<a id="expansion-form"></a>THE EXPANSION is one form at every depth. A COEFFICIENT is a token's bytes on its leaf's digits times its rows'
scales (a write row's; a read row's are left out: [scales](carry-readout.md#scales)) times the DIGITS' UNIT `255^-D` (the rows
unit-max, a digit `1 / 255` of its row's scale, [operands](../interface/operands.md); the host forms it to the call's depth, rounded
to fp32 once), formed in fp32 and narrowed to bf16 once, in the registers of the warp that steps it, from the bytes and scales the
supply staged: no expanded coefficient touches shared memory. So every write coefficient, the state, its mass and the image are in the
operands' units, the units the entry's state is loaded in, and `num` and `den` are in them over the reader factor. The arithmetic as
built, which the oracle's rule counts, is the code's ([as built](../../guides/carry-implementation.md#expansion)).

FREE AXES, answered in the kernel by measurement: how a load, a chunk of steps, a register or a pad reader's add is done; the
reuse of a partial product of the levels a readout k-step's leaves share; whether a readout warp's adds overlap its next
block's steps; the memory path's budget shared by the value lines', bytes' and scales' copies and the output's adds; which
CTAs run together. What the code does today is its guide's ([carry-implementation](../../guides/carry-implementation.md)). Reader lists written once a head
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

Blake (2026-12-12), on the spec: "i think the core important pieces are: 1. supply: 4 warps take in the per level bits, get
the token lists, issue the async copies for the consumer warps 2. fold: 8 warps take in the data from supply, expand in
registers, do not touch values, issue wgmma directly into accumulated state, and publish into smem for readout in a fast
manner 3. readout: 4 warps take in data from supply, expand in registers, wgmma directly on the state, issue REDs directly
from accumulated registers into l2 / hbm alongside our existing rulings / specs on how to write any kernel WRT smem layouts,
pipelining, branching, compile specialization"; on a spec that stated how a pad reader's add is done: "why does my spec care
about how to handle this. i certainly dont. is the spec too constraing / in the weeks on actual instructions"; "ok".

Blake (2026-11-11): "i thought i already said the form is, two fold warpgroups (split by the sparse level between them, by
values across their warps), one readout warp group that uses their published state to accumulate"; (2026-11-19) "the two fold
warpgroups are not by choce, but due to limitations on registers per thread. ultimately, we are doing things at the cta level".

Blake (2026-11-29): "we need to drop the concept of groups"; "ideally that is handled by each warp pipelining itself and
preloading it snext operand instead o actual ping pong"; (2026-11-25) "Obviously each side has its own loop order. That's
why publish has to order the smem state in a different orientation than the registers"; (2026-11-15) "we want to hit the
floor of the current design's hardware when perfectly overlapped, as close as possible"; (2026-11-23) "if we run into
that you need to stop nad let me know before doing it".

Blake (2026-12-07), on the rings: "i think the important thing is the supply does not bind and the fold and readout groups are not blocked";
asked "Does one ring per consumer, with a supply warp each, match how you picture it?": "yes". (2026-12-08), on the shared memory: "the compile
time memory thing is just about compile time allocation, that doesnt mean you cant runtime address in that allocaitron"; "ok so basically the
slots take the remainder of memory and at runtime we fit as much as we can into them"; on a ring of one slot, "if literally nothing fits except
those that have one we should support it".

Blake (2026-11-22): "many of the featurers you list i feel we plan to use or absolutely should be using, like wait group N, l2
management, Programmatic dependent launch"; (2026-11-25) "Should we pre allocate the accumulator registers before
writing anything else so we know what we are working with"; (2026-12-02) on the register split, "thats ok, we can
adjust if needed"; on the expansion, "i dont mind D > 2 having a different expansion algorithm as long as the D=2 is
actually better than the generic one in a meaningful way to justify the maintenance overhead"; (2026-12-02) on the
oracle's rule, derived values taken as ruled: "just take my preapproval here, ill ask about them later if i care".

Blake (2026-12-09), on the target: "i would accept whole carry at 260 to 280".

Blake (2026-12-09), on stating each role's sub-core, streams and hand-off costs in the kernel's own spec: "accept".
