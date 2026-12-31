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

One 640-thread CTA uses exactly two roles. Producers 0–3 own four independent streams.
Worker group s consists of warps 4+4s through 7+4s. Each producer derives its assignment and
mask addresses from immutable inputs. It needs no other producer's mask, prefix, count,
phase or progress. This includes mask setup. The cooperative planning grid is a separate launch.
Each execution lane pairs producer s with group s and has one ordered instruction stream.
Its four worker warps independently execute complete runs over their assigned rows. The
issuing warp remains fixed for a dependent accumulator. All tensor operations use one SM.
State owners publish the read image directly into its destination. A publication group
has one, two or four CTAs of a single writer and channel slice. It uses no dedicated
exchange warp, staging image or cross-stream arbiter.

The device plan supplies geometry and the storage budget. A producer supplies the list operands
in the plan's batch shape. An instruction identifies its mathematical work independently of
the worker that claims it. It names logical ranges, never a shared or tensor memory address.
The worker derives the physical partition, permutation, MMA operations and slot generations.
Bind the fold and read structures independently. Workers retain the same register allocation
when their assignments change. A change in traversal, term count or density does not select
another implementation.

### Execution and ownership

The plan fixes one of two modes per writer. Adjacent writers may use different modes.
Before reading geometry, select the record by dividing the CTA's X index by the fixed number
of boxes per writer. The physical cluster width divides that number, so every member uses the
same record. State layout persists when a later call chooses a new geometry. The number of independent fold
intervals determines worker ownership. With fewer than four intervals use concurrent
execution. Groups 0 and 1 fold, and groups 2 and 3 read. Otherwise all four groups
execute both phases sequentially. A group always
uses its own producer. Let W be two or four respectively. Each phase numbers its groups
from zero. There is no sequential mode with unequal counts. All groups publish, including
those with empty work. Each group has four ranks covering 128 rows. Multiple physical
fragments can reference the same projected mask. A worker owns a read stripe
through its entire K range and all reductions. A fold run owns every packet
repeat and issues into its assigned state interval.

The worker and its producer share two independently credited slots. The producer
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

Each page has a four-word header (run count, live packet bitmap, zero, zero), up to four
eight-word records and 32 packet columns. Count zero closes the current phase, including
empty phases. A packet holds sixteen unsigned 16-bit window offsets, two per word in
natural order, earlier ID in the low half. Pad with 65,535. Only a full 4,096-token
identity list omits IDs. Consumers ignore non-live columns.

| Word | Fold | Read |
|---|---|---|
| 0 | Absolute writer row at window start | Reference in bits 0–8, last row count minus one in 9–15, tile in 16–21 and repeats minus one in 22–27 |
| 1 | Interval, first packet and repeats minus one in the low three bytes | Absolute reader row at term and window start |
| 2 | First two bank lengths, low then high halfword | Absolute output row at window start |
| 3 | Last two bank lengths, low then high halfword | First band digit origins to eight-byte precision, one byte per level |
| 4–7 | Packed digit origins for ranks 0–3 | Transfer-aligned first X coordinate for each level |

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
Fold worker j mod W updates the interval at column jN. Its mass uses octet j mod 4.

Readout uses M=128. Number lists term-major. With T tiles per term and U lists total,
take the largest L in {4,2,1} fitting T for which WL divides U, falling back to 1.
Assign aligned L-list bundles round-robin. When U < W, list i receives workers
[floor(Wi/U), floor(W(i+1)/U)). Divide its stripe count among those workers by
the same rule. Only whole stripes change hands.

A read run covers consecutive stripes of one list within a page. All but the last have
M rows. Explicit references identify a first packet column. Identity references are
32 plus the starting packet in the window. Advance by M/16 packets per stripe.
In both modes the producer limits each read run to four stripes (512 tokens).
Explicit pages also obey the 32-packet payload limit across all records. An
identity run occupies a page by itself and carries no token IDs. Split an identity
list at the worker's stripe boundaries first, then at the repeat limit. A worker
owning all 32 stripes publishes eight pages. Every stripe retains the full K traversal.
Logical quarter (rank XOR phase-local worker index)
owns M/4 rows through all K steps. Even an empty quarter initializes every visited
operand stage on first use and participates in all readiness and completion events.
It skips digit transfers and reductions.

### Window boundaries

Start each window with fold. On a fresh first window skip publication and readout.
Otherwise all four groups first publish the old FP32 state as one BF16 snapshot.
Every publisher must see the previous fold complete. No owner can overwrite a source
before all its helpers capture it. Fold may then proceed independently of remote delivery.
Concurrent readers may prepare immediately after publication. Sequential workers finish
fold before consuming readout. Each reader waits for image readiness at the first
dependent MMA or empty close. No image can be overwritten before the last reader retires.

Within a phase there is no mathematical total order. The [carry contract](../carry.md)
governs coverage and rounding. Publish a close for every assigned phase, even if empty.
No worker may require a future instruction to retire current work. Export only after
the final fold and any restoration of its unrounded mass.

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
the same version as a busy one. Retire after final hardware completion. Each receiver counts 4W reader ranks and
arms the next version before returning one reuse credit to each source. A source
needs the entire group's credits before the next overwrite. Cluster entry publishes
initialized barriers and cluster exit protects peer memory through the last access.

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
remains acquired. Each rank has a private raw landing. Two fold stages carry separate value and coefficient
inputs. The last consuming MMA, including mass, precedes release by hardware completion.
Retire any overlapping use of the previous phase before writing the same physical storage.
Read batches two consecutive K=16 steps within one resident band, or one step for a
16-leaf band. The batch has a single ready handoff and a single completion after its
last MMA. Clear the accumulator only at the start of a stripe. Drain the last batch
before capturing the stripe. Keep independent read and fold generations across windows.
Each worker keeps its own tensor input port. Read worker i uses result shard
i mod min(W,128/S). When two workers share a result they alternate whole stripes.
The first issue waits for the preceding owner's final capture. All four ranks
release the result, including ranks with no live tokens. An empty or exhausted
stream must let its peer finish and return the shard to its initial owner.
A result can be reused while its previous owner's register reductions finish.
Where live mass shares tensor storage with a read result, preserve both unrounded partials
outside the read landing, restoring them before any fold update. The team retires its
read-side storage together before reusing it for fold, even when a stream is empty.
For one stripe, a rank whose aligned source panels cover the complete read tile
transfers them once. Only actual transfers advance the private digit barrier.
The selected digits and operand completions still advance at each band.
A rank can reuse its own landing for reduction after taking its last digit inputs.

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

Blake (2026-12-26) asked for seamless window and phase boundaries. Defer each wait
until the operation that needs its result, such as MMA issue. Keep phases in order
within a stream so future work cannot block the work it depends on.

Blake (2026-12-15): "per head for simplicity, knowing we may be able to optimize later".

Blake (2026-12-13): "on Blackwell we should decouple warps from mmas. They were only coupled on hopper due to registers."

Blake (2026-12-13): "Wrt readout, we might still want the state image, since it allows us to run readout and fold at the same time, without worrying about fold writing while we read"

Blake (2026-12-13): "I'm fine with smaller execution tile, the original way things were supposed to work is execution tile is executed densely inside itself, even if it's smaller than the mmas granularity."
