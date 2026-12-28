---
id: kernels/carry/blackwell
spec: A Blackwell CTA owns one leaf box and one 32-channel slice and folds writer packets into persistent FP32 tensor memory.
applies-to:
  - "fsla/ops/carry.py"
  - "csrc/fsla/src/carry/blackwell/**"
guide: docs/guides/blackwell/carry.md
---
## What

After the [layer selects the step](../../interface/execution.md#plan-once), the [planner](../carry_plan/blackwell.md) chooses fold and read boxes. A CTA keeps its
fold state and channel slice for all windows. The [carry contract](../carry.md) defines the arithmetic,
precision, scales and global edges. Slice zero owns mass. The public call launches the planner followed by the dependent carry.
The numerical entry accepts whole 64-token tiles and eight-channel pieces through 128 channels.
State pages use the descriptor's storage order even when both traversals differ from it.
Import full signed mantissas and FP32 mass when supplied. Export the completed state when
requested. Each slice owns its exponent byte and mantissas. Slice zero also owns the mass
and the unused exponent padding. Never read or rewrite another slice's exponent in place.

### Roles

One 640-thread CTA uses exactly two roles. Producers 0–3 own four independent streams.
Worker group s consists of warps 4+4s through 7+4s. Each producer derives its assignment and
mask addresses from immutable inputs. It needs no other producer's mask, prefix, count,
phase or progress. This includes mask setup. The cooperative planning grid is a separate launch.
A team owns the entire instruction, including its state capture, publication and reductions.
Readout assigns one group to each stream. A fold team has one or two groups
sharing one instruction. A single elected lane of the primary group's rank zero
issues every MMA for the team's accumulator. All tensor operations use one SM and local operand barriers.
State owners publish the read image directly into its destination. A publication group
has one, two or four CTAs of a single writer and channel slice. It uses no dedicated
exchange warp, staging image or cross-stream arbiter.

The device plan supplies geometry. The instruction names logical ranges, never a shared or
tensor memory address. A producer supplies the list operands in the plan's batch shape.
The worker derives the physical partition, permutation, MMA operations and slot generations.
Bind the fold and read structures independently. A change in traversal, term count or density
does not select another implementation.

### Instructions and services

One list contains the ordered active token IDs for a writer tile or a (term, read tile) pair
in one 4,096-token window. Its bits are the intersection of all present projected masks.
A missing plane is unrestricted. Clip the last window before counting. A set bit permits
work on the entire execution tile. A zero bit cannot produce a token access.

An instruction and its own list operands describe one independent batch over tokens and leaves.
A fold reduces tokens into persistent leaves. A read reduces leaves into a token partial.
Repeat counts follow from the extents and the transport cut. No instruction depends on a
predecessor's cursor. A page is a delivery unit. A 16-ID packet is an operand, never a
separate dispatch or a synchronization request.

Each page has a four-word header (instruction count, live packet bitmap, zero, zero), up to
32 four-word records and 32 packet columns. Count zero closes the current phase. Every
assigned producer closes even an empty phase. Producers without a fold stream skip that phase. Packet IDs are unsigned 16-bit window offsets in natural
order, two adjacent IDs per word with the first in the low half. Pad with 65,535. Only a
complete 4,096-token identity list omits IDs. Consumers must ignore non-live columns.

| Word | Fold run | Read stripe |
|---|---|---|
| 0 | Window | Window |
| 1 | Low three bytes are logical batch, first packet and repeats minus one | Bit 31 set, bits 16–22 give rows minus one, low nine bits give the packet reference |
| 2 | First two fragment counts, low then high halfword | Logical tile |
| 3 | Last two fragment counts, low then high halfword | Term |

Spare bits are zero. Let F be the planned fold tile volume, N = min(F,128), and A = F/N.
Logical batch d covers the next 4N leaves in fold order beginning at 4Nd. Producer d mod 4
owns the entire batch. Fragment b in [0,4) references list floor((4d+b)/A). Its count is zero
outside the box. For local repeat i, the explicit column is i × max(1,4/A) + floor(b/A).
An identity list supplies token 16 × (first packet + i) plus the local position. Each nonempty fold delivery has exactly one run. Split explicit ranges at capacity. An implicit suffix can repeat 256 times.
At N=128 there are at most two persistent owners. When the plan supplies a second group,
groups zero and one within the team prepare even and odd local repeats respectively.
The issuer takes the operands in repeat order without waiting for a nonexistent tail.
The helper never owns another copy of the state. At F1024 two batches use disjoint halves of the
same logical tile and may independently read the same immutable source.

A read stripe covers up to 128 rows of one term and tile and all its K=16 steps. Let T be
read tiles per box, G the number of terms and U = TG. Number the lists term-major.
For U ≥ 4, assign consecutive aligned bundles of min(4, max(1, floor(T/4))) lists round-robin
to the four producers. A bundle stays within a term. For U < 4, list i owns the stream range
[floor(4i/U), floor(4(i+1)/U)). Divide that list's stripe count among its streams in the
same way. No cut splits a stripe. Explicit references name the first of up to eight consecutive
columns. An identity reference is 32 plus the first packet. A page holds up to four explicit
or 32 implicit stripes. Logical quarter (rank XOR team) assigns the rows of a stripe to the
four physical warps. A rank retains the same rows through every K step.
An empty quarter writes zero on first use of each operand slot within the stripe.
It keeps each visited slot zero until the stripe ends.
It participates in every team handoff, including issue on rank zero, without a digit transfer or drain.
Its private digit generation advances only on actual transfers.

### Window boundaries

Each stream orders read w, fold w, read w+1. Skip read zero on a fresh start. Within a phase
there is no mathematical total order. The [carry contract](../carry.md) governs exactly-once
coverage and rounding. A worker must not require a future instruction to retire current work.
Capture the old state before destructive reuse. A team can update its captured FP32 intervals
while others consume the separate BF16 image. All owners publish their contributions before
waiting for the complete image. Wait for publication at the first dependent MMA. Observe and
retire even an empty version. Never overwrite an image before the last reader retires.

### Distributed image

Within each group, fold boxes and read boxes independently partition the same enclosing
rectangle. Its extent at each level is the larger private extent. Lower coordinate bits
identify the leaf in its box. Remaining bits select the rank, in increasing physical
level order. Above the enclosing rectangle, both sides enumerate boxes in fold order.
This mapping is bijective even when the traversals differ. Entry and exit state use
only the fold partition. All contributions to a read tile land at its owning CTA.

A group of one uses local shared stores. A larger group uses asynchronous cluster
stores, including self destinations. The data address and completion barrier belong
to the same receiver. Each receiver gets exactly 81,920 bytes per version, including
zero padding. All 16 local publishers also arrive once. An empty stream observes
the same version as a busy one. Retire after final hardware completion. Each receiver
arms the next version before returning one reuse credit to each source. A source
needs the entire group's credits before the next overwrite. Cluster entry publishes
initialized barriers and cluster exit protects peer memory through the last access.

### Batches and lifetimes

An owner selects a private shard. A local transaction selects a stage within it. Readiness and
reuse track visits to the physical stage. Do not derive parity from a window or instruction
number. One producer publishes each delivery. All four or eight readers return the
physical credit after taking their own snapshots. Read and fold have separate ready
generations because the reader sets can differ. No arithmetic may extend this lifetime. Each rank has
a private subrange of its team's raw storage within each phase. An alias is reusable only
after every overlapping reader is finished. Each group hands off complete operands.
Fold has a private value input, coefficient panels and hardware completion per preparing
group. All participating groups retire before the owner exposes the next state.
Read batches two consecutive K=16 steps within one resident band, or one step for a
16-leaf band. The batch has a single ready handoff and a single completion after its
last MMA. Clear the accumulator only at the start of a stripe. Drain the last batch
before capturing the stripe. Keep independent read and fold generations across windows.
Each rank finishes capturing the prior stripe's partial before signaling the next.
Where live mass shares tensor storage with a read result, preserve both unrounded partials
outside the read landing, restoring them before any fold update. The team retires its
read-side storage together before reusing it for fold, even when a stream is empty.
A rank can reuse its own landing for reduction after taking its last digit inputs.

### Tensor steps

Fold A is the BF16 value tile in TMEM. B comprises two shared BF16 coefficient panels.
Complementary 2:4 metadata separates the two lists of each sparse M=128 K=32 update. Mask
exhausted fragments and skip wholly absent pairs. Slice zero consumes the same panels as
dense A with a selector for N=8 K=16 mass. At N=16, N=32, N=64 and N=128 this takes one, one,
two and four mass operations per round respectively. Split each leaf's 16 contributions
between two fp32 partials in the same eight-column mass tile. Each partial receives at most one
nonzero update per round. Combine them only on capture. Preserve exact zeros in all
padded positions. Read uses M=128 N=40 K=16 with coefficients in TMEM and the immutable image in shared
memory. Clear the partial on first use. Retire it only after capture. Reduce valid channels
and contribute the denominator once on slice zero. Predicate global operations at the true
width and honor the [stored state width](../../state/format.md#stored-width) at page boundaries.

### Irreducible work

The table counts the full carry contract, including the logical read cost.
Each cell has one write head and 64 channels. Unless marked, it has one term per read and starts with fresh state.
The depth-four cells read a carried state. The four-term cell shares one fold across terms.
The labels below give the routing, aligned widths, token count T and seed. A byte count charges each array once in
each required direction. These are logical HBM payloads before cache effects and repeated CTA visits.

| Cell | Carry bytes | Write / read term leaves per token | Fold FLOPs | Read FLOPs | FP32 plane scalars |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alternating k4, 256 × 256, 65536, 6276 | 106,168,320 | 1024 / 1024 | 8,724,152,320 | 8,724,152,320 | 4,259,840 |
| Alternating k2, 16 × 16 × 16 × 16, 2048, 41239, carried | 27,287,552 | 1024 / 1024 | 272,629,760 | 272,629,760 | 133,120 |
| Alternating k4, 256 × 256, 65536, 53743, four terms | 207,618,048 | 1024 / 1024 per term | 8,724,152,320 | 34,896,609,280 | 4,259,840 |
| Dense, 256 × 256, 65536, 36208 | 106,168,320 | 65536 / 65536 | 558,345,748,480 | 558,345,748,480 | 4,259,840 |
| Alternating k4, 16 × 16, 1024, 59245 | 522,240 | 64 / 64 | 8,519,680 | 8,519,680 | 66,560 |
| Alternating k4, 16 × 16 × 16, 256, 18771 | 945,152 | 256 / 1024 | 8,519,680 | 34,078,720 | 16,640 |
| Alternating k4, 16 × 16 × 16, 65536, 18771 | 33,062,912 | 256 / 1024 | 2,181,038,080 | 8,724,152,320 | 4,259,840 |
| Alternating k4, 16 × 128 × 32, 65536, 18771 | 62,128,128 | 2048 / 2048 | 17,448,304,640 | 17,448,304,640 | 4,259,840 |
| Alternating k2, 16 × 16 × 16 × 16, 65536, 41239, carried | 60,555,264 | 1024 / 1024 | 8,724,152,320 | 8,724,152,320 | 4,259,840 |

- Each token reads G + 1 sets of digits, G + 1 fp32 factors and 64 BF16 values and writes 65 joint fp32
  outputs. Charge `T × ((G + 1)(ΣB + 4) + 128 + 260)` plus one pass over N/16 state pages of 3,200 bytes
  per bound direction. Fresh with exit takes one pass, carried with exit two, stateless none.
  Preparing scale products is outside the isolated carry launch.
  The planning launch accounts for the masks separately. Repeated reduction traffic and workspace reads depend on
  the selected tiling.
- Multiply the declared support widths on each side, taking k for sparse levels and the whole width for dense. Each resulting
  leaf contributes 65 multiply-adds per token, two FLOPs each. These are the contraction sizes at declared support.
  Quantized zeros can reduce useful work. The read column includes the entry-state contraction. For a known zero
  entry, its first min(W,T) rows contribute zero, including the entire read term when T fits one window.
- Per token, all terms reduce their listed leaves into 65 FP32 outputs. Fold reduces writers into 65 FP32 fields per leaf.
  Only one mass column is semantically needed. The other seven, physical M and K padding and repeated global adds
  are execution costs. No particular number of atomic instructions is mandated by the recurrence.

## Why

Blake (2026-12-17): "Migrate to precomputed scales and a joint plane, including the affected callers and specs".

Blake chose local tensor operations and four-warp preparation groups. At N=128 a team
can use eight warps to prepare different repeats of one instruction. Separate tensor mass keeps every value bank available.
Blake (2026-12-19), on the partial block going back before its rows are reduced: "release before reduciton ok".

Blake (2026-12-26) asked for seamless window and phase boundaries. Defer each wait
until the operation that needs its result, such as MMA issue. Keep phases in order
within a stream so future work cannot block the work it depends on.

Blake (2026-12-15): "per head for simplicity, knowing we may be able to optimize later".

Blake (2026-12-13): "on Blackwell we should decouple warps from mmas. They were only coupled on hopper due to registers."

Blake (2026-12-13): "Wrt readout, we might still want the state image, since it allows us to run readout and fold at the same time, without worrying about fold writing while we read"

Blake (2026-12-13): "I'm fine with smaller execution tile, the original way things were supposed to work is execution tile is executed densely inside itself, even if it's smaller than the mmas granularity."
