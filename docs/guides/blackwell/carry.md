# Blackwell carry layout and scheduling

The [planner](../../specs/kernels/carry_plan/blackwell.md) gives each CTA a box of leaves and divides it into
execution tiles. The [carry](../../specs/kernels/carry/blackwell.md) keeps the box's state in tensor memory
across windows. For each tile, the listers find the tokens that write to it. A copier gathers one burst of
those tokens, the expanders form their coefficients and the issuer adds their contributions to the state.

## Measurement boundaries

All three entries allocate their workspace before timing. Use the same input draw and restore the
in-place state between samples. The names below are relative to `//csrc/fsla/src/`.

| Target | Subject | Measured work | Untimed preparation |
| --- | --- | --- | --- |
| `carry_plan:time` | `kernel_carry_plan` | One planning launch | Allocate the plan and ranges |
| `carry:time_fold` | `kernel_carry_fold` | One launch of the fold | Prepare factors and the plan once |
| `carry:time_fold_prepared` | `prepared_carry_fold` | Refresh factors, then issue the planner and the dependent fold on one stream | Allocate the plan and factor buffers |

Use `carry:time_fold_climb` for iteration on five representative sparse and dense cells. Verify
fold performance on all 34 cells with `carry:time_fold`. Any narrower diagnostic stays in the
owning worktree. The fold updates state without the carry read phase. Reserve `carry:time` for
complete carry.

The two kernels each have their own `:check`, `:lint` and `:sanitize`, and their counters are
`carry_plan:inspect` and `carry:inspect_fold`. Inspect the same
isolated launch that the kernel timing entry measures. Its instruction counts apply to that launch alone.
Use the prepared entry to measure the overlap and cost of the combined call. A stamped call binds both launches
before either one runs. The fold's oracle, `carry:oracle_fold`, includes planning and holds the state it leaves.

## Call workspace

The [execution selector](../../specs/interface/execution.md#memory-handle) cuts the logical sequence on window
boundaries. For a step of L real tokens the layer requests T = 64 × ceil(L/64) positions from the producer.
The planner and allocator use T for every operand and for the workspace, including the final partial window.
For example, 40 real tokens require 64 positions and two mask words per masked digit.

The worst-case layout in `common/plan/carry_plan.h` starts with a 384-byte record for the box, traversals,
ring allocation and range bases for up to 16 terms and one writer at four levels. Each base counts digits
from the end of the record. Multiply it by the number of write batch-heads, T/32 and four to get a byte
offset. Each level reserves its full aligned width and starts on a 64-byte boundary.

For each write batch-head and its G terms, charge M masked digits, counting the union of read levels G times.
Reserve 4M × (T/32) bytes after the record. Charge the same number for projected masks. A tied mask can use
less. For total aligned width B, depth D and the op's value width d, the routing rows, scales and values take

    (G + 1) × T × (B + 4D) + 2Td bytes.

Also charge 4T bytes per writer for the prepared writer product and 4TG for the read products when D
exceeds one. A one-level read aliases its contiguous scale. The factor arrays and digit planes are head-major.
The two zeroed sums are also head-major with consecutive token rows. This global budget excludes per-CTA memory.

## Cooperative planner

A CTA has 128 threads. Compute the grid from the number of supplied mask words, capped by cooperative
residency for the compiled kernel and the actual card. At least one CTA participates even on a dense call
with no masks. Every CTA signals its dependent grid immediately. CTA zero assigns its first warp the decision.
The other warps can prepare independent work but must all reach the same cooperative publication barrier.

The deciding warp loads density bytes across the write, terms and levels before the first probability update. Keep
one probability and visit count per assigned density entry, two competing scores and the selected extent.
Doubling an extent consumes the previous probability. Schedule different levels or read terms independently.
A candidate needs one multiply and one subtraction for q(2e) from q(e), a product over levels for visits and
a weighted sum over the write and terms. Only the winning geometry and its traversals, range bases and ring bounds leave
the warp. The inputs and one result occupy separate global regions.

After publication all four warps write disjoint ranges, including the deciding warp. A range owns one output
word and e adjacent input words. Group each warp's requests into contiguous strips. Issue the next strip
before reducing the current one. Budget two input strips in registers, a partial OR, output address and range
indices. For a non-aliased output the minimum work is e word loads, e−1 binary ORs and one word store.
Measure launch to publication separately from publication to exit, with one mark per warp at either edge
and one phase stamp at each of geometry, rendezvous and range writing.

### Instruction targets for geometry selection

The first warp assigns eight lanes to each possible growth axis in storage order, innermost first.
Within each group a lane owns a prefix with log volume 4 through 10. The spare lane and any longer
prefixes duplicate the final volume. A three-round butterfly finds each side's minimum independently.
A ballot on equality chooses the first lane, so an equal score retains the smaller tile. The full warp
then chooses the largest nonnegative benefit, with the first matching group breaking ties.
In `select_geometry`, each round doubles the box until it reaches the cluster volume. Score tile
prefixes only up to one CTA's volume. Keep the winning visits as the next round's baseline.

Transpose the density data once. Each of the 32 lanes owns one level of two terms, eight terms apart,
with the first four lanes also staging writer data. Issue the density loads before building the traversal keys. For each
density entry store q at each of the nine powers of two in a named shared tile. Use a nine-word row
stride. Concurrent row writes at one power visit distinct banks. When scoring, each instruction reads
one row, so equal addresses broadcast and different powers occupy distinct banks. The warp rendezvous
precedes any read of another lane's data. This costs at most 2,448 bytes a CTA.

Pack log extents as bytes. Each side needs one PRMT to visit levels in density order, one subtraction
and clamp per level to spend the prefix, and one PRMT to restore declared order. For the write and each term issue D
independent shared loads per candidate, then D−1 multiplies. Cancel the common product of aligned widths
from all scores. Keep the reciprocal prefix volume exact by a power-of-two scale. Budget two packed
permutations per side, three packed shapes, the running scores and visits, and up to two sets of four
probabilities while summing term costs. Inspect the register peak of this warp against the residency
of the entire planner. A higher peak affects all 128 threads even though one warp selects.

For the value strips, `CarryLayout::partition` compares the available bytes with the cost of doubling
the allocation up to `kMaxUnits` strips per header per active writer. Each successful comparison adds one
to the log of the strip count in base two. The fold pools the resulting strips across writers.

### Instruction targets for range writing

Use one mask plane per grid Y coordinate. All CTAs reach publication, including a CTA that owns no mask.
Within a plane flatten consecutive digit rows. The aligned width and extent are powers of two with the
extent dividing the width, so the range index is the input word index shifted by log2(extent). Keep all
loop-invariant row products and plane bases outside the strip loop. An absent mask has no plane. At extent
one read the input at the consumer and issue no range store.

Target the following SASS for a warp on 256 adjacent 32-bit mask words. The private input plane is contiguous
and 16-byte aligned. Handle a final strip with predicates on complete 16-byte loads. No vector spans a level
boundary. Inactive lanes contribute zero and participate in all warp collectives. Issue both 128-word halves
before consuming either. In the steady loop, reduce the held words enough to release their vector registers,
refill those same registers and finish the current output stores. At extent 256 the single warp OR completes
before refill. For smaller groups, schedule independent shuffles on both halves across the refill.

| Extent | Warp loads | Lane OR instructions | Cross-lane work | Warp stores |
| --- | --- | --- | --- | --- |
| 2 | 2 LDG.128 | 4 LOP3 | None | 2 STG.64 |
| 4 | 2 LDG.128 | 4 LOP3 | None | 2 STG |
| 8–64 | 2 LDG.128 | 4 LOP3 plus one per shuffle | Two independent trees of log2(e/4) SHFL.XOR | 2 predicated STG |
| 128 | 2 LDG.128 | 4 LOP3 | 2 REDUX.OR | 2 leader STG |
| 256 | 2 LDG.128 | 4 LOP3 for eight words | 1 REDUX.OR | 1 leader STG |

Two current vectors and two prefetched vectors take at most 16 data registers per lane, plus two partials,
two address pairs and the strip indices. With 128 threads a CTA and 64 resident warps, a 32-register peak
fits the register budget before allocation rounding. Account for the geometry phase's peak as well. Audit
the hot loop for back-to-back loads into distinct registers, address recurrences, the first use of each
vector, loop-carried registers and predicate placement. Compare the partial strip separately. Count visits
from the compiled region on the card. A static instruction count over every alternative overstates each trip.

## Launch and state ownership

In `csrc/fsla/src/carry/carry.cu`, `cluster_bits` tries permitted cluster sizes in descending powers of two.
For B blocks on S SMs the unclustered budget is ceil(B / S) waves. For C CTAs per cluster, query the unstamped
kernel's resident cluster count R and skip sizes with no residency. Take the first size for which
ceil((B / C) / R) fits that budget. The fallback is one CTA per cluster. The planner and carry use the same size.

The fold sources are in `csrc/fsla/src/carry/blackwell/`. In `carry_arm.cuh`, warp 7 reserves tensor memory.
The CTA initializes the barriers and the shared tile of ones, then synchronizes within the CTA and cluster.
Warps 8–15 form four pairs by warp index modulo four. The first member of each pair clears its quarter of
the coefficient ring. In `State::enter` the pair splits the state's slabs by parity, decoding channel groups
from the entry pages or writing zeros. Slice zero also loads the stored mass when present. The issuer waits for
both groups to signal `captured` before issuing the first update.

## Placement in tensor memory

`Tensor` in `storage.cuh` maps each slab of 128 leaves to N consecutive columns, where N is the channel
share plus eight. Each column holds one 32-bit word in each of 128 lanes. For row i in fold order,
the first column is floor(i / 128) × N. The lane is

    32 × (floor(i / 16) mod 4) + 16 × (floor(i / 64) mod 2) + (i mod 16).

The same lane holds the coefficients for that row. The warp's rank selects 32 lanes. Its index within
the pair selects 16 of them.
The first `Tensor::kFold` columns hold FP32 state. The coefficient ring follows, with eight columns for
each of `kSteps` steps of 16 BF16 writers. The layout reserves another N columns at `Tensor::kPartial`
within the 512-column allocation.

One stage holds two steps for a slab. A burst spanning L slabs takes L consecutive stages, beginning at
(burst number × L) mod `kFoldStages`. L is one for a tile smaller than a slab. Larger tiles span a power
of two of the slabs, so a burst fits without wrapping. A burst with at most 16 writers occupies the same
space even though the issuer skips its second step.

## Shared memory

`Storage::Tiles` in `storage.cuh` and `CarryLayout::fixed_bytes` in
`csrc/fsla/src/common/plan/carry_layout.h` account for the same allocation. Fixed storage covers controls,
headers, index arrays, packets, publication offsets, the image reservation, `Staged`, `ListedIds` and
`ListedWords`. The budget also charges the alignment allowance and the tile of ones inside `Payload`.

Each burst slot has a value region and a routing region.

- `Storage::payload_skip` aligns the value strips to a swizzle boundary inside `Payload`. Slot j uses
  strips 2j and 2j + 1. Each strip holds 16 rows of BF16 values across the channel share. The tile of
  ones follows all allocated strips.
- `Staging::make` sizes the routing data for one slot. The batch level is the first level in fold order.
  Each token needs its FP32 writer factor, a 16-byte line per block of 16 batch-level digits and a four-byte
  piece per aligned group of four digits touched on each other level. `Storage::staged_slots` places the
  first slots in `Staged`. When the tile spans more than `kGroups` batch-level blocks, `Staging::spare`
  also makes the space after the ones tile available.

The `units` argument to `Sync::make` is the sum of both strip allocations. Starting at one slot, the fold
doubles the depth up to `kBurstSlots` while both the strips and the routing data fit. The coefficient
ring has room for `Sync::turn` bursts, equal to `kFoldStages` divided by the slabs per burst. The smaller
of the slot count and `Sync::turn` limits how many bursts can hold coefficients at once. If there are
more slots than that, a copier can gather the next burst before its coefficient stages are free.

## From masks to updates

The [warp roles](../../rules/kernels/roles.md) in `carry_arm.cuh` share two kinds of records in `handoff.cuh`.
A `Batch` protects a list of token indices and burst descriptions. A `BurstSlot` protects the operands
of one burst. The two lifetimes overlap.

| Signal | Producer | What the consumer can do |
| --- | --- | --- |
| `Batch::listed` | One lister | Read the header, indices and burst words. |
| `Batch::freed` | All `kReaders` warps | Refill the batch. |
| `BurstSlot::ready` | Copier, on completion of its asynchronous copies | Read the staged factors and digits. |
| `BurstSlot::filled` | Participating expanders, with the copier accounting for the others | Issue the burst's tensor operations. |
| `BurstSlot::released` | Issuer, on completion of the burst's tensor operations | Reuse the slot and its coefficient stages. |

### List and order the bursts

In `stream.cuh`, `FoldLister` assigns warps 0 and 6 alternating groups of adjacent tiles. A single tile
uses only warp 0. Each lane intersects a 32-token word across the masked levels for each page of the window.
With no masks every live word qualifies. The lister fetches the next group's words while listing the last
tile of this group.

Lane counts give each lane a disjoint range in `ListedIds`. The lister packs tokens from one tile into
bursts of up to `kBurstTokens` writers. A `BurstWord` records the first destination row, token count and
offset into the batch's indices. Several tiles can share a batch. A tile that exceeds the remaining space
starts a fresh batch. If it exceeds `kBatchTokens`, the lister splits it across batches by extraction round.

Each lister cycles through `kBatches` entries. The header gives the burst count and a last-batch bit, so
even an empty window has an explicit end for each active lister. `BatchWalk` drains one lister through
that bit before visiting the next. All copiers, expanders and the issuer therefore assign the same sequence
numbers to bursts, continuing across windows. Each warp contributes one arrival to `freed` even if it
skips every burst in that batch.

### Gather the operands

Warps 1, 2, 4 and 5 run `FoldCopier`. The rotation is the smaller of the slot count and `kCopiers`.
Burst n goes to copier n modulo the rotation and slot n modulo the slot count. Each slot thus has one
copier across laps. After the preceding release, the copier writes n to `Stream::holds` and credits
`filled` for every expander outside the tile.

The copier looks up its next burst word before issuing the current copies. `strips` gathers both value
strips in 16-byte lines using the caller's token stride. `digits` assigns one token per lane and copies
its factor and routing bytes. Missing channels and unused token positions supply zeros. The copier ties
`ready` to completion of the copies.

### Expand the coefficients

For a tile smaller than 128 leaves, each 16-row block selects one expander. For example, a 32-leaf tile
starting at row 64 uses blocks 4 and 5, handled by warps 12 and 13. A tile spanning whole slabs uses all
eight expanders on every slab. `FoldExpander::window` ballots the burst words to find its group's work.

An expander can skip enough bursts to see the same barrier parity twice. For tiles smaller than a slab,
`follow` checks `Stream::holds` until the requested burst is within one lap, then waits for the preceding
use of that slot to finish. A group that processes every burst can track parity directly.

Before writing coefficients for burst n, the expander waits for its copies and for the release of burst
n − min(slot count, `Sync::turn`). That release protects whichever storage wraps first. The initial barrier
phases admit the first use. `settle` completes the previous burst's TMEM writes and signals `filled`
before the warp can block on work that needs those writes. It also drains the final burst of each batch.

`FoldExpander::fill` multiplies the writer factor by 64 and combines it with the other levels' bytes
in FP32. It loads the batch-level byte matrices transposed and widens the bytes to BF16 scaled by 1/64.
The scales cancel when the packed BF16 factor and byte pairs multiply. The warp writes two coefficient
stripes per slab and contributes one arrival for the whole burst.

### Issue and exit

Warp 7 runs `FoldIssuer` in sequence order. It fetches the next burst word ahead and forms the current
descriptors and row mask while testing `filled`. The elected lane issues a 128-row tensor operation per
slab for the first 16 writers and a second when the burst contains more. The row mask disables all
16-row blocks outside the tile. Both steps accumulate into the same FP32 state, with the first of the
eight extra columns accumulating mass. A single commit releases the slot after the last slab.

The issuer commits `done` after the last window. Warps 8–11 wait for it and run `State::exit` across all
slabs if an output state is bound. The CTA and cluster rendezvous before warp 7 releases tensor memory.

To check the [schedule](../ilp.md#a-loop-a-level), run
`bazel test //csrc/fsla/src/carry/blackwell/tests:test_storage`. The host replay in
`tests/integration/fixtures/carry_storage_probe.cu` exercises the batch and slot barriers in `stream_run`.
For the compiled kernel, use [warpline](../building-with-warpline.md) to inspect the overlap of loads and
their consumers, including the [registers held by memory instructions](../ilp.md#held-operands).
