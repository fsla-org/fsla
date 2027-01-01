---
id: kernels/carry/blackwell
spec: A Blackwell CTA owns one leaf box and one 32- or 64-channel slice and folds writer packets into persistent FP32 tensor memory.
applies-to:
  - "csrc/fsla/src/common/carry/**"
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
requested. Each slice owns its mantissas and the exponent for each stored 32-channel group. Slice zero also owns the mass
and the unused exponent padding. Never read or rewrite another slice's exponent in place.

### Roles

An 896-thread CTA has four producer warps and two teams of twelve warps.
Each producer derives its assignments, masks, counts and progress independently.
The cooperative planning grid is a separate launch. In each team, one group
loads digits, one loads values or drains results, and one expands coefficients
and issues tensor operations. Each group has four ranks. Matching ranks work
on the same operand rows. The value and expansion groups also own state I/O.
Each accumulator has a fixed issuer. All tensor operations use one SM.
State owners publish the read image directly into its destination. A publication group
has one, two, four, eight or sixteen CTAs of a single writer and channel slice. It uses no dedicated
exchange warp, staging image or cross-stream arbiter.

The device plan supplies geometry and the storage budget. A producer supplies the list operands
in the plan's batch shape. An instruction identifies its mathematical work independently of
the worker that claims it. It names logical ranges, never a shared or tensor memory address.
The worker derives the physical partition, permutation, MMA operations and slot generations.
Bind the fold and read structures independently. Workers retain the same register allocation
when their assignments change. A change in traversal, term count or density does not select
another implementation.

### Execution and ownership

Before reading geometry, select the record by dividing the CTA's X index by the fixed number
of boxes per writer. The physical cluster width divides that number, so every member uses the
same record. State layout persists when a later call chooses a new geometry.
Four producers distribute the fold intervals when at least four exist.
Otherwise only streams 0 and 1 produce fold pages. All four produce read pages.
Team t takes stream t and, when assigned, t+2 in alternating page order.
After one stream closes, finish the other. Each warp follows this order
independently and preserves both cursors between phases. The team owns
each assigned fold interval and each complete read stripe through its reduction.
Multiple physical fragments can reference the same projected mask.

Each producer has two independently credited slots. The producer
may publish the next page while its worker executes the current one. Every
rank can use its private phase parameters without consulting a peer. The
assignment and register grant stay fixed across phases.

Assign independent tokens to lanes first. Within a fold token, split the slowest
varying level first, then subdivide each range along faster levels until the
available lanes or whole eight-leaf vectors are exhausted. Every lane owns a
contiguous range in traversal order. One lane owns a read token at M=128. Coefficient values never select a different path.

For each side, multiply the outside digits in reverse traversal order, from
slowest to fastest. Apply the leading vector last. Reuse the FP32 product of an
unchanged prefix within the same token and range. Both values and mass consume
the same rounded coefficients.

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

Each page has a four-word header, up to four
eight-word records and 32 packet columns. Count zero closes the current phase, including
empty phases. A packet holds sixteen unsigned 16-bit window offsets, two per word in
natural order, earlier ID in the low half. Pad with 65,535. Only a full 4,096-token
identity list omits IDs. Consumers ignore non-live columns.

The header holds the run count and live packet bitmap. Its last two words
hold the absolute reader and output rows at the start of the window for
a read page. They are zero on fold and close pages.

| Word | Fold | Read |
|---|---|---|
| 0 | Absolute writer row at window start | Quarter 0 |
| 1 | Interval, first packet and repeats minus one in the low three bytes | Quarter 1 |
| 2 | First two bank lengths, low then high halfword | Quarter 2 |
| 3 | Last two bank lengths, low then high halfword | Quarter 3 |
| 4–7 | Packed digit origins for ranks 0–3 | Transfer-aligned first X coordinate for each level |

Each quarter word gives its packet reference in bits 0–8, its actual last
row count (0–32) in 9–15, the tile in 16–21 and repeats minus one in 22–27.
The producer adds two packet columns per preceding quarter to the reference.

The packed digit origins and per-level transfer coordinates use the product
order of the corresponding traversal. The final slot is the leading level.
Each transfer still names its physical routing plane through the CTA layout.

Reserved bits are zero. Unused fields are ignored. Immutable CTA tables supply later band
coordinates, selector sequences and descriptor seeds. Physical generations, progress and
barrier state never travel in an instruction. The rank binds the work and prepared
operands once per run. Issue consumes the same tile or interval key.

Let F be the fold tile volume, N = min(F,2S), A = F/N and b = 128/S banks per operation.
Interval j takes b consecutive N-leaf fragments beginning at bj. Bank k references list
floor((bj+k)/A) or has length zero outside the box. Packet column i × max(1,b/A) +
floor(k/A) gives the IDs for local repeat i. Identity lists use the first packet and
repeat index. One delivery carries one fold run. An identity suffix can repeat 256 times.
For W fold producers, stream j mod W supplies team j mod 2 with the interval at column jN. Its mass uses octet j mod 4.

Readout uses M=128 and W=4 producer streams. Number lists term-major. With T tiles per term and U lists total,
take the largest L in {4,2,1} fitting T for which WL divides U, falling back to 1.
Assign aligned L-list bundles round-robin. When U < W, list i receives streams
[floor(Wi/U), floor(W(i+1)/U)). Divide its stripe count among those streams by
the same rule. Only whole stripes change hands.

A read run covers consecutive stripes of one list within a page. All but the last have
M rows. Explicit references identify a first packet column. Identity references are
32 plus the starting packet in the window. Advance by M/16 packets per stripe.
The producer limits each read run to four stripes (512 tokens).
Explicit pages also obey the 32-packet payload limit across all records. An
identity run occupies a page by itself and carries no token IDs. Split an identity
list at the stream’s stripe boundaries first, then at the repeat limit. A producer
owning all 32 stripes publishes eight pages. Every stripe retains the full K traversal.
Logical quarter (rank XOR twice the team index)
owns M/4 rows through all K steps. Even an empty quarter initializes every visited
operand stage on first use and participates in all readiness and completion events.
It skips digit transfers and reductions.

### Window boundaries

For a fresh call start by folding window zero. After folding window w,
publish the resulting state for readout of w+1 if that window exists.
Readout of w+1 completes before folding w+1. For a continuation, first
publish the imported state and read window zero. Export the final state
directly when requested. There is no final publication without a reader.

All 24 numerical warps rendezvous between phases, even if a group
has no assigned work. Producers advance their own streams independently.
A window with readout receives its read instructions and close first.
Only assigned streams publish fold instructions and a fold close.

Within a phase there is no mathematical total order. The [carry contract](../carry.md)
governs coverage and rounding. Publish a close for every assigned phase, even if empty.
No worker may require a future instruction to retire current work. Export only after
the final fold.

### Distributed image

Within each group, fold boxes and read boxes independently partition the same enclosing
rectangle. Its extent at each level is the larger private extent. Lower coordinate bits
identify the leaf in its box. Remaining bits select the rank, in increasing physical
level order. Above the enclosing rectangle, both sides enumerate boxes in fold order.
This mapping is bijective even when the traversals differ. Entry and exit state use
only the fold partition. All contributions to a read tile land at its owning CTA.

A group of one uses local shared stores. A larger group uses asynchronous cluster
stores, including self destinations. The data address and completion barrier belong
to the same receiver. Each receiver gets exactly 2(S+8) × (32768/S) bytes per version, including
zero padding. Each of 16 local ranks arrives once. An empty stream observes
the same version as a busy one. After the previous image retires, fold may
reuse its storage for digit transfers. Before each distributed publication,
every receiving CTA must retire its local fold transactions and arm the new
image before granting permission to every sender. This includes the first
publication of a fresh call. All senders wait for all their receivers.
Readers acquire the image before the first dependent MMA or at empty close.
Cluster entry publishes initialized barriers and cluster exit protects peer
memory through the last access.

### Batches and lifetimes

An owner selects a shard. A local transaction selects a stage within it. The assignment
determines who may write. The preceding generation's release determines when that write
may begin. A slot address alone grants no ownership. The storage contract names every
producer, required reader, visibility edge and release event, including aliased uses.
Hold a slot from the first conflicting access through the last actual consumer.
Readiness and reuse track visits to the physical stage. Do not derive parity from a window
or instruction number. One producer publishes each delivery. Return one credit
per reader after its final use of the page. Both phases advance the same
sequence, including closes. An ID reference is valid only while its slot
remains acquired. Each of the twelve readers returns one arrival, including
on empty closes. Expansion can release after taking its snapshot. The
other roles retain a page through their last reference to its token IDs.

Each fold packet uses one value operand and one coefficient panel. The value
rank publishes the scale separately so the expansion rank can capture it
before the previous operand is free. The issuer joins the two groups and
commits once after all value and mass operations for the packet.

Each read team owns one 32-column tensor input and one private result. A batch
covers the smaller of 64 leaves and the resident band. It issues one, two or
four dense K=16 steps in order. No batch crosses a band or an image descriptor
segment. One ready handoff covers all its stores. One completion after the
last MMA releases the whole input. Clear the accumulator only at the start
of a stripe. Keep read and fold generations independent across windows.

Within a fold team, one digit rank supplies each group of expansion ranks
whose transfer requests are provably identical for the whole call. Matching
requires the same ordered rows, validity and aligned digit panels at every
visit. Unproven matches use private rings. All readers return the raw credit
after capture. Scale slots, coefficient destinations and arithmetic stay
rank-local. Readout keeps one raw ring per rank.
Only real transfers advance their cursors. The expander releases a landing
after capturing its final dependent bytes. Readout retains the aligned
outside rows in registers until a new transfer replaces them. An input
completion advances once per committed batch, independently of raw transfers.

A separate result credit advances once per stripe. The issuer commits to it
after the last batch. All four drain ranks observe that result generation. Each rank
signals after its final tensor capture, including ranks with no live rows.
Only the first MMA writing the next result waits for all four signals.
The mass octets stay outside both result tiles. The digit rank can fill
available stages without waiting for the result drain. Retiring the current
result cannot depend on a future page.

### Tensor steps

For an explicit bank with two contributing ranks, each rank owns the coefficient
rows for one half of physical K and all leaves of the bank. Value channels stay
partitioned by rank. Consecutive rectangles and other bank geometries partition
the coefficient leaves over the contributing ranks. Each live coefficient has one writer.

Fold A holds BF16 values in TMEM. A pair of banks shares one interleaved B panel
with complementary 2:4 metadata for sparse K=32. Exhausted positions supply zero. On slice zero, use the same panels as A against a selector with
eight FP32 output columns for mass. Split each leaf's 16 contributions between two
unrounded partials. Only the low partial receives entry mass. Combine at capture.
The auxiliary selector may use M = 64 for N = 16. Both main products use M128.

Read uses dense M × (S+8) × 16 with coefficients in TMEM and the immutable image in shared
memory. Clear the partial on first use. Capture only after the final commit. Reduce valid
channels and contribute the denominator once on slice zero. Predicate global operations at
the true width and honor the [stored state width](../../state/format.md#stored-width) at page
boundaries. Export uses a common exponent for each 32-channel group within its rank.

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

Blake chose local tensor operations and four-warp preparation groups. Separate tensor mass
keeps every value bank available. Blake's criterion for assigning additional groups is
independent useful work that hides latency. The instruction budget includes any arithmetic
and control repeated by those groups. Retaining the worker register allocation across phases
avoids making a worker wait for an unrelated group to return registers.
Blake (2026-12-19), on the partial block going back before its rows are reduced: "release before reduciton ok".

Blake chose worker-wide phase boundaries so both numerical phases can use the
same physical storage. Publishing between a fold and the following readout
also makes the image storage available during fold. Independent producers
can keep preparing work throughout the worker transitions.

Blake (2026-12-15): "per head for simplicity, knowing we may be able to optimize later".

Blake (2026-12-13): "on Blackwell we should decouple warps from mmas. They were only coupled on hopper due to registers."

Blake (2026-12-13): "Wrt readout, we might still want the state image, since it allows us to run readout and fold at the same time, without worrying about fold writing while we read"

Blake (2026-12-13): "I'm fine with smaller execution tile, the original way things were supposed to work is execution tile is executed densely inside itself, even if it's smaller than the mmas granularity."
