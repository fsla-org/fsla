---
id: kernels/intra/blackwell
spec: One Blackwell CTA owns two read blocks of a window, scores each tile pair's levels with exact tcgen05 Grams, merges them in registers and contracts the summed weights against the values with tcgen05.
applies-to:
  - "fsla/ops/intra.py"
  - "csrc/fsla/src/intra/blackwell/**"
guide: docs/guides/blackwell/intra.md
---
## What

The [intra contract](../intra.md) fixes the within-window term, its operands and its planes. On `sm_100a` a CTA occupies one
SM. The [window](../window.md) W is the prefill's. A READ BLOCK is 128 consecutive tokens of a window, two routing tiles; a
WRITE TILE is one routing tile, 64 tokens; a TILE PAIR is a read block against a write tile no later than it. A READ SLICE
is 32 digits of one level of one term for a read block: one Gram step's read side, 8 columns of tensor memory.

### Ownership

A window holds W / 128 read blocks. Read block i covers write tiles 0 through 2i + 1, so its work grows with its place. A CTA
owns one batch and write head, one window and two read blocks, k and W / 128 - 1 - k. W is a multiple of 256, so the read
blocks pair up: a window has W / 256 CTAs and each has the same W / 64 + 2 tile pairs, whatever W the arm is compiled for.
It owns every term of its head and the whole value width. A short
last window runs only the read blocks that hold a token, and a CTA with none exits. No CTA waits on another. CTAs join only
through their reductions into the planes.

### Roles

| CTA warps | Owned work | Why warps of its own |
| --- | --- | --- |
| 0–7 | Eight scale warps, two a lane quarter, turn a group's scores into the tile pair's BF16 weights. | A hardware constraint: a warp reaches only its own lane quarter of tensor memory, and a level's scores for a write tile exceed one thread's registers. |
| 8–11 | Four drain warps, one a lane quarter, bring the read slices into tensor memory, and load a finished read block's sums out of it and reduce them into the planes. | An independent chain: loads from global memory and reductions the L2 serves, once a read block. And the compiler's: the scale warps' loop is at its registers. |
| 12 | One issuing lane orders every tensor step of the CTA and commits each group. | A hardware constraint: one thread issues the tensor steps, back to back only where its warp issues nothing else. |
| 13–14 | Two supply lanes copy into shared memory each write tile's coefficients, a lane, and its values with its write factors, a lane. | An independent chain each: a stage's release follows no other role's waits. |
| 15 | In a call whose every level has 16 digits, one widening warp turns each write stage's bytes into BF16 in place. In any other call, no role. | An independent chain: it waits on copies that land when the memory serves them, a wait that would hold the issuer's Grams. |

### The nest

A CTA runs its read blocks in turn, the one with fewer tile pairs first. Within a read block it takes the head's terms in
groups, all G where their read slices fit tensor memory. For a group it visits the write tiles in order, within a
tile pair the group's terms, and within a term the levels two at a time.

1. **Stage.** Every Gram step takes its read side from tensor memory, and tensor memory holds the read slices of the terms
   in hand. The drain warps bring them there through registers: each thread loads its own token's lines from the bundle
   and its warp stores them, so no read coefficient crosses shared memory or the copy engine. A group's slices are
   brought once and stay for its whole pass over the write tiles; the next group's, or the next read block's, follow
   once the last Gram that reads the old ones has committed. Where one term's slices alone exceed the columns,
   those that fit stay and the rest pass through two swap slots, each brought again for every tile pair ahead of the
   steps that read it: one slot is stepped while the other is filled. A read thread loads one contiguous
   32-byte slice, or 16 bytes for a 16-digit level. On the write side the supply lane copies a 16-digit level
   as one block. Wider levels land directly in swizzled panels through a tensor map. The values use a separate
   tensor map in one or two 64-channel slices. In a call whose every level has 16 digits
   both sides' digits are widened to BF16 on their way, exactly: the read side by the drain warps as they store it, the write side in
   its stage by the widening warp. In any other call nothing is widened.
2. **Score.** For a term and a pair of levels the issuer issues both levels' Grams, each level into its own score tile,
   and commits the pair's steps as one group; where a term's depth is odd its last level is a group alone.
   A level's steps all accumulate into its tile. Different levels never share a tile: a pair's weight is the product of
   its levels' scores.
3. **Merge.** The scale warps load a pair's two score tiles into registers as soon as the pair's commit lands, which
   frees both tiles for the next pair. An integer score converts to FP32, which is exact; a BF16 step's score is
   FP32 already, and exact. They multiply the pair's two. At
   depth three or four the two pairs' products multiply in FP32, the first carried in registers. They then
   multiply by the write token's prepared factor and the read token's prepared product for the term, and clear every entry
   whose write token is later than its read token.
4. **Sum the terms.** The scaled weights of a tile pair's terms in hand add in FP32 in registers. The sum rounds once to
   BF16 and is stored to tensor memory.
5. **Contract.** The issuer steps the weights against the write tile's values and a tile of ones, into the read block's
   accumulator. Every group and every write tile of the read block adds into that one accumulator.
6. **Drain.** After the read block's last tile pair of its last group the drain warps, one a lane quarter, load its sums to registers,
   which frees the accumulator for the CTA's other read block: the registers are the second buffer. They then reduce
   the sums into the planes four FP32 words an instruction a thread, the channel groups the call's value width holds
   and no other. The planes are head-major, so a read token's row
   and a read block's masses are each contiguous. Where the later block brings no slice after its first tile pair, one
   group and no swapped slice, the first block's reductions are spaced across the later block by the drain warps themselves, one a warp
   and then about a microsecond asleep, never issued as one run; what is left when the later block ends is reduced at
   once: a run of reductions fills the memory queue and holds the instructions behind
   it. Otherwise the row is reduced at once, since a held row and a slice in flight do not fit a drain thread. The last
   drain is the CTA's tail, with nothing behind it to hold; the drain warps issue it alone, the L2 setting its pace.

### Tensor steps

Both steps are single-CTA with M = 128, one lane a read token.

| Step | Operands | N | K | A | B | Destination |
| --- | --- | --- | --- | --- | --- | --- |
| Gram, a call with a level wider than 16 digits | u8, exact s32 sums | 64 write tokens | 32 digits a step, a level one to eight steps | The read slice in tensor memory | Write coefficients in shared memory | The level's score tile |
| Gram, a call whose every level has 16 digits | BF16, exact FP32 sums | 64 write tokens | 16 digits, a level's one step | The read slice in tensor memory | Write coefficients in shared memory | The level's score tile |
| Value | BF16, FP32 sums | The arm's stored width plus eight | 16 write tokens a step, four steps a tile pair | Weights in tensor memory | Values and the ones behind them in shared memory | The read block's accumulator |

The write coefficients are K-major. A level of 32, 64 or 128 digits occupies one 64-row panel
swizzled at its row width. A 256-digit level occupies two consecutive panels of 128 digits.
A 16-digit level stays unswizzled. Beside a wider level its step takes zeros as its second K half.
When widened, the first eight digits occupy the original line and the last eight lie one block farther on.
The launch restores the power of two used to widen each digit in the digits' unit.
The first of the value step's eight mass columns is live. One lane is elected
for the call and issues every step. A commit group is one pair of levels' steps of one term, or one tile pair's value steps.

### Hand-offs

- Supply to issuer: a write stage of a tile's coefficients and its values, both behind the barrier of the tile pair's
  first write stage, which completes when both copies have landed. A write
  stage is reusable after the commit of the last group that reads it.
- Where the widening warp runs, supply hands the write stage to it, and it to the issuer once the stage's rows are widened.
- Issuer to drain warps: the commit of the last Gram that reads a slice, which frees its columns. Drain warps to
  issuer: the slices stored.
- Issuer to scale warps: a pair of levels' commit. The scale warps release both score tiles once they hold the pair's
  scores. Where there are two sets of score tiles the issuer steps the next pair into the other set meanwhile.
- Scale warps to issuer: a tile pair's weights stored. The value group's commit releases the weight set and the values.
- Issuer to drain warps: the commit of a read block's last value group. The drain releases the accumulator after its
  last load, and the next read block's first value group waits for that release.

Grams run ahead of the value steps: the issuer never waits on the scale warps while a Gram can be issued, and the scale
warps' work for one tile pair overlaps the following pairs' Grams and the previous pair's value steps.

### Tensor memory

One allocation of 512 columns, 128 lanes, at every arm.

| Tenant | Columns | Last use |
| --- | ---: | --- |
| Score tiles, two a set: two sets where a term of the arm's widest levels fits beside them, otherwise one | 128 a set | The scale warps' load |
| Weight sets: one beside two sets of score tiles, two beside one | 32 a set | The consuming value group's commit |
| One accumulator | The arm's stored width + 8, at most 136 | The drain's load |
| Read slices | The columns left, 8 a slice | The last Gram that reads the slice |

### Registers

The CTA enters at 128 registers a thread and moves them between its warpgroups, one count a warpgroup.

| CTA warps | Registers a thread |
| --- | --- |
| 0–7 | 160 |
| 8–11 | The arm's stored width + 32: 64, 96, 128 or 160 |
| 12–15 | What is left of the CTA's: 128, 96, 64 or 32 |

A scale thread holds a level's 32 scores in flight, the pair's 32 products, the first pair's 32 carried and the terms'
32 sums. A drain thread holds its read token's row of sums, the stored width, or two batches of slices.

### Shared memory

The write stages and the values' stages are two rings, as deep as shared memory allows and both the same number of tile
pairs ahead: [the one list](../../../rules/kernels/pipelines.md#one-ordered-division) shared memory is divided by grants a tile pair of
both at a time, after two each. A tile pair's values land behind the barrier of its first write stage, so their ring cannot be the
deeper, and a deeper write ring alone is no faster on any timed cell. The third tile pair is what hides the copies' latency. A block of ones follows each values stage, where the value step reads its mass columns; the ones are written
once, at entry. At a stored width that fills half a slice the mass columns lie in the last slice's own token lines, where
the copy lands zeros, and the scale warps write their ones there once the stage is full. The barriers are a fixed tile of the arm. The rings share one run-time tile, since the widths
and G are run time, and the zeroed block closes it: a step states its second K half as a distance forward of its first. No read coefficient is held in shared memory.

A read token's prepared product is an exception to [where an operand waits](../../../rules/kernels/pipelines.md#where-an-operand-waits):
each scale thread loads its own from global memory into a register, a term a tile pair, ahead of the commits of the scores it
multiplies, which hide the load. Staging a read block's in shared memory is no faster on any timed cell and slower on one.

The launch function decides from the call:

1. The terms in hand: all G where their read slices fit tensor memory. Otherwise the terms are taken in groups, each as many
   terms as fit. A further group costs the write tile's copies and one value group a tile pair.
2. Only where one term's slices alone do not fit do some of them pass through the swap slots, at their bytes and a hand-off a slice
   a tile pair. No split into groups avoids it there, and wherever one does it is the faster.
3. A write stage holds every level the terms in hand read of the tile, so the tile is copied once for them: a pair of
   levels with one term in hand, which takes its pairs in turn, and all the levels with several. A widened
   stage takes twice its levels' bytes. The rings hold the most tile pairs that fit, and at least two.

Every call of the contract fits, and its cost grows a slice or a group at a time. No path depends on a density or a mask.

### Architecture features

- Tensor memory of 128 lanes and 512 columns, its loads and stores a warp's lane quarter.
- tcgen05 single-CTA steps from an operand in tensor memory: integer u8 with s32 sums at K = 32, and BF16 with FP32
  sums at K = 16; commit groups arriving on barriers.
- Bulk copies from global to shared memory and tensor-map copies with 32-, 64- and 128-byte swizzles.
- Four-wide FP32 reductions from registers into global memory.
- A 32-bit integer to FP32 conversion; packed FP32 to BF16 rounding; a packed BF16 multiply.
- Per-warpgroup register reallocation, transaction barriers, a warp's sleep of a stated time and programmatic dependent
  launch.

A card whose integer tensor rate is cut replaces the staging, the Gram and the conversion alone
([formats](../../precision/formats.md#cut-int8)).

### Irreducible work

Each cell has one write head and 64 channels. The intra reads no mask, no density and no state, so a cell's density and
entry state change nothing here. The window is 4,096 tokens. The labels give the routing, the aligned widths, the token count T
and the seed.

| Cell | Intra bytes | Causal pairs | Gram FLOPs | Value FLOPs | FP32 plane scalars |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alternating k4, 256 × 256, 65536, 6276 | 93,061,120 | 134,250,496 | 137,472,507,904 | 17,452,564,480 | 4,259,840 |
| Alternating k2, 16 × 16 × 16 × 16, 2048, 41239, carried | 1,073,152 | 2,098,176 | 268,566,528 | 272,762,880 | 133,120 |
| Alternating k4, 256 × 256, 65536, 53743, four terms | 194,510,848 | 134,250,496 | 549,890,031,616 | 17,452,564,480 | 4,259,840 |
| Dense, 256 × 256, 65536, 36208 | 93,061,120 | 134,250,496 | 137,472,507,904 | 17,452,564,480 | 4,259,840 |
| Alternating k4, 16 × 16, 1024, 59245 | 471,040 | 524,800 | 33,587,200 | 68,224,000 | 66,560 |
| Alternating k4, 16 × 16 × 16, 256, 18771 | 125,952 | 32,896 | 3,158,016 | 4,276,480 | 16,640 |
| Alternating k4, 16 × 16 × 16, 65536, 18771 | 32,243,712 | 134,250,496 | 12,888,047,616 | 17,452,564,480 | 4,259,840 |
| Alternating k4, 16 × 128 × 32, 65536, 18771 | 49,020,928 | 134,250,496 | 47,256,174,592 | 17,452,564,480 | 4,259,840 |
| Alternating k2, 16 × 16 × 16 × 16, 65536, 41239, carried | 34,340,864 | 134,250,496 | 17,184,063,488 | 17,452,564,480 | 4,259,840 |
| Alternating k2, 16 × 16 × 16 × 16, 65536, 30517, four terms | 47,710,208 | 134,250,496 | 68,736,253,952 | 17,452,564,480 | 4,259,840 |

- Bytes: each token's G + 1 sets of digits and G + 1 prepared FP32 factors and its 64 BF16 values are read once, and its
  65 FP32 sums written once: `T × ((G + 1)(ΣB + 4) + 128 + 260)`, the digits over whole 64-token tiles. A write tile is
  read again for every read block that covers it; those are execution costs of the tiling.
- Pairs: a window of w tokens has w (w + 1) / 2 pairs whose write is no later than their read.
- Gram: each pair, term and digit is one multiply-add, two FLOPs: pairs × ΣB × G × 2.
- Value: the terms' weights add before the contraction, so each pair contributes 65 multiply-adds whatever G is. The
  other seven mass columns, the acausal entries of a tile pair on the diagonal and a 16-digit level's zeroed half step are
  execution costs.
- Each token and write head has 65 sums. The semantics require one reduction a sum and no particular number of global adds.

## Why

Blake (2026-12-17): "intra is just FA4 basically".

Blake (2026-12-17): "My plan for the design is basically each CTA will loop / pipeline token tile major, level minor, read term
minor minor"; then, on the term outside the level, "So we should do term outside level?" and on the nest read block, write
tile, term, level: "1 ok".

Blake (2026-12-17): "int mma is int tcgen05 that accumaultes into tmem, unless there is some complexity there".

Blake (2026-12-17): "Then I think you need to apply the scales. Then you execute tcgen05 against shared value plane of that toke
tile".

Blake (2026-12-17), on the planes: "Should we just flip it so it's batch head token channel"; "Codex is fine to switch layout
for y".

Blake (2026-12-17): "We know integer is 2x. On b300 though it's much slower."

Blake (2026-12-17), on each level's score converted to FP32 on its own and the drain by four-wide reductions from
registers: "12 ok".

Blake (2026-12-17), on four CTAs a window, each a read block k and its mirror: "3 ok"; on the widths and G at run
time: "6 ok".

Blake (2026-12-21), on the depth and the widest level's step count as compiled axes, an arm each: "why can't we just
template on these things so the compile is parralel"; "Yes I approve but we should still ensure we only template what
matters".

Blake (2026-12-21), on scoring 16-digit levels in BF16, the read side widened by the drain warps as they store it and the
write side by the warp that had no role: "Ok to try g"; then, in the same calls, on two sets of score tiles and one weight set
in place of one set and two: "Ok"; then on the same at every width, wherever one term's slices still fit beside them: "Ok".

Blake (2026-12-17), on the read product folded into the weight, the zeroed block, the one issuing lane, the scores loaded to
registers at once, and the terms' weights summed before the rounding: "458 ok".

Blake (2026-12-17), on two score tiles alive at a time and one tile shape at every arm: "That makes sense".

Blake (2026-12-17), on the sixteen warps and their roles: "1 ok".

Blake (2026-12-17), on fitting: "You are just applying our scaling rules. When we have resources we use them, when we don't
we scale down and use others, here being traffic".

Blake (2026-12-20), on the drain warps pacing their own spaced reductions with a sleep of a microsecond, testing
without waiting whether the later block has ended, and the issuer's tick a tile pair removed: "ok".

Blake (2026-12-20), on a tile pair's coefficient copy and its value copy completing one barrier in place of one each:
"ok".

Blake (2026-12-20), on one commit a pair of levels in place of a commit a level, the scale warps waiting once, loading
both score tiles and releasing both together: "I approve A".

Blake (2026-12-18), on the Grams run ahead of the value steps, no write stage narrower than
the tile's levels, the next read block staged while the current one computes and the last drain hidden as far as it can
be, each of them what the kernel rules already require: "ok lets keep them and ignore the rest".

Blake (2026-12-19), on how the read side reaches tensor memory: "i see that the register to tmem bandwidth is much higher. if
thats the case yeah, we should go registers to tmem by default unless there is a good reason not to".

Blake (2026-12-19), on refusing a routing too wide for tensor memory: "we should still be generic to any cell, and gracefully
degrade as one form"; on the read side: "there is no point copying more data than we need right. if each tensor step operates
on a level term at a time, why is the "queue" / pipeline not just the tensir-step sized compoentns of each level term,
ordering in a way that achives TMEM locality"; on read slices always in tensor memory, the terms grouped to fit and the
slices that still do not fit brought again a tile pair: "yes"; on bringing them again from global memory over holding them in
registers: "ok, re-fetch seems to make sense".

Blake (2026-12-22), on swapping slices only where one term alone does not fit, and one more group wherever it does, the faster of
the two when both were timed: "ok".

Blake (2026-12-19), on the rings' depth: "why is tha tneeded vs just taking as deep as space allows, balcned across rings";
on the rings as deep as shared memory allows, the same number of tile pairs ahead in both, and on the ones behind every
values stage at every arm: "ok".

Blake (2026-12-18), on one accumulator: "is it basically instead of double buffering tmem, which is expensive, we double
buffer registers, whcih are less needed, and have the accumualtor only wait for us to move the data into regiseters"; on
taking it: "yes".

Blake (2026-12-19), on the registers a thread of each warpgroup: "ok"; then, on a drain thread at the stored width
plus 32 since the compiled arms spilled below it, the reductions spaced only where the later block brings no further
slice, the scale warps not joining the last drain since four drain warps reach what twelve do, and the term's read
factor loaded a term a tile pair: "our 4 decisions look ok".

Blake (2026-12-21), on where an operand from global memory waits: "you should be pipelining in smem unless you are going to reuse
the operand for a lot of compuation, e.g. directly in registers or moving it into tmem for many steps, so the relative latency is
low"; on the read factors left loading straight from global memory as an exception to it, once both forms were timed on one card: "ok".

Blake (2026-12-17), on the drain a lane quarter at a time: "sure as long as we hide latency".

Blake (2026-12-19), on the reductions: "we should be careful about reductions, its important to space them out to avoid MIO
front of line blocking".
