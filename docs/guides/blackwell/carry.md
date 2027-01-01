# Blackwell carry layout and scheduling

The [planner](../../specs/kernels/carry_plan/blackwell.md) publishes a fold box, a read box and their traversals.
The [carry](../../specs/kernels/carry/blackwell.md) holds its fold box and channel slice across
all windows. Four producers each own a queue. Each twelve-warp team consumes up to two queues.
The workers publish the entry state before each read, except for the omitted
first read of a fresh call. The read completes before that window's fold.
The next read sees the newly folded state. A requested export uses the final fold.

## Shared carry components

The headers under `csrc/fsla/src/common/carry/` implement the launch geometry, scheduler,
page delivery, digit and scale supply, fold issue, physical state mapping, publication
and direct value drain for all three numerical passes. The forward readout and the
scan contractions consume different operands. Each pass uses its own plan record
and the same [resource helpers](../pipelining.md#sharing-a-resource).
A page credit, an operand completion and capture of a team result advance on different events.
Keep the counters separate even when two resources use the same depth.

## Measurement boundaries

Use `carry_plan:time` for the planner. The carry package declares `carry:time_climb` for five
representative sparse and dense cells and `carry:time` for all 34 cells. Both measure one carry
launch over an already prepared plan and scale products. Allocate workspace and restore entry
state outside timing. Keep narrower diagnostics local and remove them before submission.

Inspection uses the same numerical launch. Only the separate planner has stamped arms.
The ordinary binding prepares the workspace on the same stream. Isolated replay reuses
that plan only with the original immutable masks, density, geometry and storage. Reset
the joint planes and restore any in-place entry before another sample. The carry oracle checks the numerator, denominator and any requested
exit state from one call. State-only consumers request exit state and ignore both output planes.

## Call workspace

The [execution selector](../../specs/interface/execution.md#memory-handle) cuts the logical sequence on window
boundaries. For a step of L real tokens the layer requests T = 64 × ceil(L/64) positions from the producer.
Carry inputs and workspace use T even in the final partial window. The layer allocates its returned vectors or hidden results at logical length.
For example, 40 real tokens require 64 positions and two mask words per masked digit.

The layout in `common/plan/carry_plan.h` starts with a 128-byte aligned record for each writer.
The first mask region begins at 128 times the number of writers. Both launches bind the original
and projected bases once. For each present plane a writer reserves the same number of bytes as
in its original mask. Consecutive token words use the compressed pitch inside that slice.
Even a plane with one token word per digit starts each writer on a 64-byte boundary.

For each write batch-head and its G terms, charge M masked digits, counting the union of read levels G times.
Reserve 4M × ceil(T/32) bytes per writer after the records. Charge the same number for projected masks. A tied mask can use
less. For total aligned width B, depth D and the op's value width d, the routing rows, scales and values take

    (G + 1) × T × (B + 4D) + 2Td bytes.

Also charge 4T bytes per writer for the prepared writer product and 4TG for the read products when D
exceeds one. A one-level read aliases its contiguous scale. The factor arrays and digit planes are head-major.
The two zeroed sums are also head-major with consecutive token rows. This global budget excludes per-CTA memory.

## Cooperative planner

A CTA has 128 threads and one probability table. Grid Y indexes supplied planes or a single
empty slot. Divide cooperative capacity by Y and give grid Z up to one slot per writer. Use
the remaining capacity along X for contiguous strips of the largest single-writer plane. Cap X
at the number of 1,024-word blocks in that plane. A mask-free step uses X = 1.

Every CTA signals its dependent grid immediately. Its first warp selects writers starting at
the linear CTA index with a stride of the full grid size. Retire all table reads before reuse.
Lane zero writes the selected record and derives the route from ordered log extents in registers.
Every CTA participates in one grid publication, including when writers outnumber CTAs.

The deciding warp loads density bytes across the write, terms and levels before the first probability update. Keep
one probability and visit count per assigned density entry, two competing scores and the selected extent.
Doubling an extent consumes the previous probability. Schedule different levels or read terms independently.
A candidate needs one multiply and one subtraction for q(2e) from q(e), a product over levels for visits and
a weighted sum over the write and terms. Only the winning boxes, traversals, publication group and storage bounds leave
the warp. The inputs and records occupy separate global regions.

After publication all four warps write disjoint ranges, including the deciding warp. A range owns one output
word and e adjacent input words. Group each warp's requests into contiguous strips. Issue the next strip
before reducing the current one. Budget two input strips in registers, a partial OR, output address and range
indices. For a non-aliased output the minimum work is e word loads, e−1 binary ORs and one word store.
Measure launch to publication separately from publication to exit, with one mark per warp at either edge
and one phase stamp at each of geometry, rendezvous and range writing.

### Instruction targets for geometry selection

The first warp assigns eight lanes to each possible growth axis in storage order, innermost first.
Within each group a lane owns a prefix with log volume 4 through 11. Any longer
prefixes duplicate the final volume. A three-round butterfly finds each side's minimum independently.
A ballot on equality chooses the first lane, so an equal score retains the smaller tile. The full warp
then chooses the largest nonnegative benefit. Divide the current extent exponent by
`Reuse::kGrowthBucketBits` to get the bucket. Give each maximum-gain group a positive
priority decreasing with its bucket and all other groups zero. A second warp maximum
and a ballot select the first matching group in storage order. Keep the gain at full
precision through the first comparison.
In `select_geometry`, each round doubles the box until it reaches the box volume. Score tile
prefixes only up to one CTA's volume. Keep the winning visits as the next round's baseline.
Bind the two visit prices once with `Reuse::for_channels`. Fold the depth-dependent
digit bytes into these prices before the first candidate. Use them for the growth
benefit, local prefixes and both sides of the cluster comparison. Only the distributed
candidate pays the remote image charge.

Use the same `ClusterLaunch` settings for occupancy and execution. Above eight
CTAs, enable nonportable cluster sizes before checking the compiled kernel's
maximum and resident cluster count. In `physical_cluster`, compute the local wave count
with integer ceiling division and allow one additional wave for every four
complete local waves. Compare the clustered count against this integer budget.
The scans apply the same rule with their own residency and the forward width as a ceiling.

After local selection, assign a lane to each combination of group size and
fold prefix. Derive the read prefix from the enclosing volume. Reject any
axis used by both prefixes and any group larger than the launch envelope.
One reduction and ballot pick the largest positive saving. Every logical
group fits in one physical cluster. Split off the rank bits first when
decoding a block. Use a single enclosing origin in fold order, then add
each side's rank digits to its own origin.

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

The winning fold span determines physical N. The planner and the launch use
the same allocation envelope. The two traversals retain their logical extents.

### Instruction targets for range writing

Use one mask plane per grid Y coordinate. All CTAs reach publication, including a CTA that owns no mask.
Within a plane take writers starting at grid Z rank, advancing by grid Z size. Flatten consecutive
digit rows of one writer only. Grid X and warp rank assign disjoint 256-word strips within that
writer. Retire the last stores and reconverge before taking the next writer. The aligned width and extent are powers of two with the
extent dividing the width, so the range index is the input word index shifted by log2(extent). Keep all
loop-invariant row products and plane bases outside the strip loop. An absent mask has no plane. At extent
one read the input at the consumer and issue no range store.

Target the following SASS for a warp on 256 adjacent 32-bit mask words. The private input plane is contiguous
and 16-byte aligned. Handle a final strip with predicates on complete 16-byte loads. No vector spans a level
boundary. Inactive lanes contribute zero and participate in all warp collectives. Issue both 128-word halves
before consuming either. In the steady loop, reduce the held words enough to release their vector registers,
refill those same registers and finish the current output stores. At extent 256 the warp OR of the held strip can issue between
the two vector loads of the refill. For smaller groups, schedule independent shuffles on both halves across the refill.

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

## Producer and worker execution

Use the [instruction contract](../../specs/kernels/carry/blackwell.md#instructions-and-services).
The single-producer queue is the only producer-to-worker handoff. The producer does
not compute hardware addresses for the worker. Each lane advances one page epoch across assigned phases, including each close.
One immutable per-CTA traversal binding is visible after initialization. After that a
producer can proceed all the way through a window without waiting on another producer.

### Independent mask batches

Give lane l token positions 128l through 128l+127 of each list. Mask word j is at
4l+j relative to its window. Select the original mask for extent one and the planner's
projected mask otherwise. The writer base advances by ceil(tokens/32) times the aligned width in words.
Each token word within that writer advances by the aligned width divided by the extent. The column is the origin plus the tile coordinate on that axis, in units
of the extent. Use wide pointer arithmetic. Equal projected columns within a bundle
can share a load. For successive bundles of the same term and window, retain
the four intersected common words while every non-varying column stays fixed.
The key includes all coordinate bits of those columns, even for absent planes.
Load up to four consecutive columns as a vector only when the address
is aligned and the entire vector belongs to the plane.

Hold four words per list in registers. Start the next batch before consuming the current
one's counts whenever both are available. A batch never mixes terms. Intersect before
counting, clip the final word, and suppress every word beyond the actual end. Bypass
enumeration for a complete identity window. A partial final window needs explicit IDs.

Form the four word counts per list. Scan lane totals in five shuffle steps, packing two
list counts per 32-bit register. Their sums cannot exceed 4,096. Within a lane add the
preceding words' counts to its exclusive prefix. This gives each bit a unique sorted
output position. Enumerate four words independently, interleaving each arithmetic step
across the four. For word x, let m = x−1. The low-bit position is popcount(m AND NOT x).
The carry from x + 0xffffffff is one exactly when x is nonzero. Use it as the store
predicate and advance x to x AND m. Each live word writes one ID per iteration.
The four halfword addresses advance together. Check that each IADD3 supplies a
predicate to its own store and that one vote terminates the warp loop. Computing the
maximum word population before the loop adds another reduction per list.

The producer owns 1,024 halfword positions plus skew and alignment. For B lists the
capacity per list is 1,024/B. Add 16 × (b + (b AND 2)) bytes to list b's starting
address. Clip by ordinal before the bit loop. Keep the input words and prefixes
intact and take just the ordinals inside each slice. Only words touching a cut require
individual bit selection. Emit each ID once. An empty list requires
no token load or stored packet. Initialize final padding before publication. For a fold,
take the largest explicit count to cut pages, then cover any remaining identity suffix.
For read, stripe cuts precede page cuts. A term with fewer active lists than slots
can still issue a complete short stripe. Do not infer count or ownership from a
neighbor's page, parity or progress.

Apply the compile-time `kReadRepeats` limit to both kinds of read run.
`ReadStripe::kCapacity` also accounts for the number of explicit packets
that fit on a page. Mask any packet beyond that cut. For a full list,
`ReadProgram::identity` binds the coordinates once and emits one record
per page over the assigned stripe range. Advance the absolute packet
reference by eight per stripe and shorten the last run to the remainder.
Each page takes and returns its own credit. A full window with one owner
and a limit of four starts at references 32, 64, 96, 128, 160, 192, 224
and 256. Publish a single close after all lists in the phase.

### Publication and snapshot

Each stream has two 1,184-byte slots. A slot contains a 144-byte header
and record block, 1,024 bytes of explicit IDs and two 64-bit barriers.
The producer carries its page base and the XOR of its two addresses.
The twelve consumer warps in team t alternate streams t and t+2 until one
closes. Finish the other stream in order. Count every close, including
an empty phase.

PagePair packs both page addresses for a stream into one register.
Each half holds a 16-bit word offset from the arena. The pages start
on 16-byte boundaries, leaving the two low bits for parity and stream
side. Use the low half for the current page. On advance, exchange halves
and toggle the retired page's parity. On the first close, take the other
stream before switching to single-stream execution. At phase exit use
the side tag to restore the two cursors in producer order.

For visit p select slot p mod 2 with parity floor(p/2) mod 2. Reserve
against the opposite free parity. The producer loads both halves of its
packet before reserving the page. It stores records, header and valid
vectors, orders the writes, synchronizes its warp and publishes once.
Every warp waits on ready and reads the count. A fold page has one run.
Read its four work words together. Digit and expansion ranks also load
their selected origin. For readout, lane 16h+4s+i reads word i from
plane h of record s. Only the digit group needs the second plane.
Expansion returns its arrival after capturing the fields it needs.
The other roles release after their final token ID access. Each reader
also releases an empty close.
Never reset the cursor between phases or at a window boundary.

Place half h of packet c at vector index 2c + (h XOR ((c >> 2) AND 1)).
The two halves of adjacent packets remain within their own 32-byte
range. Eight consecutive publishing lanes hit distinct bank quartets.
For a fold, a group of four lanes reads a single pair of IDs. Select
packet (local repeat << list shift) + first bank list. For readout, use
the quarter's prepared reference plus the stripe offset. Lane p reads
pair (p mod 16)/2 of packet floor(p/16) within its quarter. Integer
divisions round down. Mask the load on absent packets, empty rows and
implicit runs. Identity references synthesize consecutive token IDs.

### Accounting for worker setup

Count each intermediate at its natural frequency and at the frequency in the compiled
program. Use the [instruction budget](../../rules/kernels/instruction-budget.md) for
both producers and workers. For each item record the computing lane, the consuming
lanes, its representation, the live interval and the instruction that permits reuse.

| Scope | Work to account for |
|---|---|
| Call and CTA | Geometry, traversal, tensor allocation, state mapping and publication routes |
| Phase and owner | Group assignment, register budget, private base addresses, stage strides and participants |
| Instruction | Logical ranges, list references, tile projections, common coordinates and descriptor origins |
| Distinct token visit | Actual token ID, global row address and applicable scale |
| Distinct outside tuple of a token | Ordered FP32 product and its conversion for the leading vector |
| Leading vector | Load and conversion over the uses that can share its live registers |
| Coefficient | Final scale and placement in the consuming layout |
| Physical batch | Ready arrivals, issuer wait, descriptor increments, tensor operations and completion |
| Version or stripe | State preservation, capture, publication, reductions and retirement |

Trace page acquisition and release on a nonempty page and a close.
Count producer stores and worker loads separately. Check the payload
address arithmetic inside the fold repeat and read stripe. Include the
first successful wait, and account for retries separately. Compare the
compiled table reads with two vector loads per rank and phase.

### Resource lifetime

Warps 0–3 each produce one stream. Warps 4–11 load values during fold
and drain results during readout. Warps 12–19 expand and issue. Warps
20–27 load digits. Within each range the first four warps serve team zero
and the next four serve team one. The first four numerical groups own
the sixteen state partitions. Only those groups publish. Keep independent
generations for pages, landed digits, scales, operands and results.

The physical visit index is 2w for read and 2w+1 for fold. XOR with one to
obtain the logical phase key used by the mask walk. A producer serving both
phases starts at zero for a continuation or one for fresh state and increments
by one. A read-only producer starts at zero or two and increments by two.
Each visits the scheduler through one loop. Every emitted close advances
its stream. Producers do not participate in barrier 15, which joins all
768 worker threads and orders the phase overlay. All six numerical groups
join after publication, readout and fold, including empty and unassigned ranks.

## Storage and register grants

Use CarryBlock::Teams for launch, occupancy and admission in all three passes.
Its 896 threads enter at 72 registers each. The four producers receive 96
per thread. Each role below has eight warps. All three allocations use
63,488 of the 64,512 entry registers.

| Pass | Digits | Values | Arithmetic |
|---|---:|---:|---:|
| Forward | 40 | 64 | 96 |
| Ascending | 32 | 64 | 104 |
| Descending | 32 | 72 | 96 |

The ascending arithmetic ranks retain the leading factors across a rectangle.
The descending value ranks retain the entry grant for paired FP32 seeds.

Keep the 16 KiB control prefix and 92 KiB reservation for image and routes.
The next 4 KiB contain 1 KiB of selectors, 1 KiB of coordinates and eight
256-byte ServiceEdges. Each rank has six raw credits, two scale credits
and two 16-float scale slots. Read raw credits are in the prefix.

Starting at 112 KiB, allocate 1,536 bytes per stream. Offsets 0 and 128
hold four 32-byte rank records each for fold and read on the two team
indices. Offset 256 holds the second page of each stream. The first page
remains in the control prefix. Eight threads prepare the phase records.
Each rank reads its own two vectors at phase entry.

| Phase | First vector | Second vector |
|---|---|---|
| Fold | Panel, landing, supplier credit base, private service base | TMEM input, completion base, raw depth, first list and stride shift |
| Read | Landing, coordinates, raw credit base, partial | TMEM input, completion base, logical quarter, packed segment shift and depth |

For B=128/S banks and N=min(F,2S), project span=max(8,NB/4) leaves.
Each supplier uses a quarter of the team pitch per landing. Fold
landings start at 16 KiB and overlay only the retired image. Divide the
image size (80 KiB at S32 or 72 KiB at S64) by twice the fold pitch,
round down and cap at six. Read landings use the same calculation with
the high arena of 106 KiB starting at 118 KiB and the read pitch.

The high arena holds fold panels until the phase join. One panel takes
128N bytes except at N128 where it takes 8,192. Each team has two
panels. The read band projects at most 28 words over at most 128 leaves.
Drain results directly from TMEM in channel vectors.

### Tensor maps and execution

The numerical contract uses one 2-D U8 map family per level on each side. Flatten batch,
plane and token to row, keeping the aligned level width as byte stride. Require 128-byte
tensor bases. Prepare X widths 16, 32, 64 and 128 through the level width. Each has a
one-row gather descriptor and a rectangle of 16 fold rows or 32 read rows. Use unit element
strides, no interleave, no swizzle and zero fill. A sub-line selects its containing 16 bytes
and retains its displacement. An explicit group supplies four active-row coordinates,
substituting a negative coordinate for each missing member and suppressing empty groups.
Arm the actual transferred bytes. The reserved pitch includes padding between planes.
Only full implicit packets or quarters use rectangles. A gather lands each four-row group
at a multiple of 128 bytes. Use a group stride of four times max(32, transfer width), keeping
the four rows contiguous inside the group. Rectangles stay contiguous for all 16 or 32 rows.
The expected byte count excludes padding between groups. Keep signed row coordinates in range.

Flatten the descriptors into one array per side. At level i, width column c and
rectangle bit b, use slot (2i + b) × 4 + c. The host encoder and the worker share
this calculation. Keep one table base. Fold selects its handles and X coordinates once per run.

At CTA setup, reverse the side's traversal into a packed byte permutation.
Apply it to digit shifts, extents and absolute origins. Physical masks stay
in level order. The per-level words of the digit layout have a seven-bit
projection mask, four-bit digit shift, five-bit gather map index, eight-bit
offset in 128-byte lines and eight-bit transfer width. Adding four to a
gather map index selects the rectangle for that same physical level.

Fold and read use the same rectangle and gather primitives. Outside panels take 16 bytes
per row, so a gather group has a 128-byte stride there. Only the final panel
needs a variable stride. For fold, use the transfer's retained landing addresses
and the origin displacements to bind expansion. Arm one transaction for
all live groups in a rank. Worker::gather_packet issues two gather groups
per burst at S64 and one at S32. This bounds the number of simultaneous
coordinate and descriptor operands. At S64 each rank has at most eight
explicit rows, so one burst suffices. At S32 a rank can gather four groups.
Skip a missing group and pad a partial group with inactive coordinates.
An identity packet uses a 16-row rectangle at either share.

For read, bind the lane's row and leading address once for its stripe.

At CTA setup compare consecutive aligned read coordinates within a tile.
Store a reuse flag in bit zero of the origin word. The selectors retain the
low three bits of each digit. Start each stripe with a transfer and retain
the aligned bytes in registers while the coordinates stay unchanged.
Advance through the band table to select an octet in each outside row.
A changed origin consumes the next raw landing. Select handles before the group loop. For every four active rows load one shared vector of signed coordinates
before forming the landing addresses for the group. Issue all levels against
it. Inspect the back edge for four R2UR transfers and
one gather per level. A wide address calculation in that loop pays once per request.
The width, offset, traversal and tail remain data. Only the level count controls
the number of issue sites.

Reserve 512 TMEM columns. State occupies 0–255 and metadata 256–263.
During fold, team t starts at 264+16t. Each of its two value
slots occupies eight columns. During readout, team t owns 32 consecutive input columns starting at
264+32t. Its result starts at 328+t(S+8). The four persistent mass octets
start at 480, 488, 496 and 504. The last result ends before column 480
at both shares.

### Private read results

Each digit rank waits for free before issuing the first copy and arms
ready with the actual transaction bytes. The matching expansion rank
captures the full aligned rows and signals free immediately. Only real
transfers advance the ring. A team reuses its tensor input as a whole. Observe the preceding input
completion before the first conflicting store. The issuer commits separately to the
result credit after the last batch. Its ready phase advances only once per
stripe. A parity test for a future input completion can succeed before
the stripe starts if input generations wrap within a stripe. All four drain ranks return one arrival
each, after their final tensor load or an empty capture. Only the next stripe’s
first issue depends on that release. Keep the result and input phases independent.

## Worked instruction and lifetime checks

A fold packet represents sixteen adjacent list positions. For a two-bank
explicit operation split token parity between ranks and preserve the
value-channel assignment. Otherwise partition the leaves. Split the rank
span at max(8,span/2), cutting the slowest varying extent first. Use
u = lane XOR ((lane AND 6) << 2). For a leading width clamped to the cut
of 16 or 32 also XOR ((lane AND 4) << 1). Only the coefficient row,
K and leaf cut use u. Value and scale ownership use the original lane.
For example lanes 12 through 15 take adjacent token positions 6 and 7.
A seven-token tail disables the odd value and its scale load.

Bind both ID layouts in Worker::lane_cut. Select the mapping at record
entry and apply the record's sub-line displacements to the retained
addresses and selectors. For explicit paired ranks, subtract the
side from the bank length before comparing the token ordinal with
the signed number of rows left. Digit warps stop when their assigned
rows run out. Expansion still visits the scale and operand slots for
every packet. Its predicated loads give zero without accessing a raw
slot or advancing the raw cursor. Advance the page-local ID displacement
by the number of lists times 32 bytes. Bit seven selects the line swap.

FoldSupply binds the raw landing and credit once per CTA. Compare the
aligned origins for rank bits one and two against rank zero. The packed
digit coordinates use disjoint power-of-two fields, so a later destination
cannot change which rank bits select different lines. Keep incomplete bank
groups private. When masks or a short window permit explicit rows, also
distinguish list indices and even versus odd rows. Equal counts alone
cannot establish sharing.

Each team prefers supplier rank two or three among equivalent ranks.
Initialize its free credit with the group size. Each reader captures
with its own low nibble and releases once. Keep the original ring depth
and advance only on live visits. The digit supplier binds its coordinates
from the read record at phase entry. Other digit ranks skip fold work
but still acquire and release every page, including closes.

The digit group fills landings independently of the two operand slots.
Worker::bind_values binds the window base, token stride and scale owners.
Worker::fold_values uses doubled 16-bit token IDs and a stride in
halfwords. Valid IDs are below 4,096, so doubling a live low ID cannot
carry into its high neighbor. A live high ID always has a live low
neighbor. The 64-token minimum, signed row limit and 128-channel
maximum bound the product of head count and channel width to 32 bits.

If the first packet occupies slot one, process it alone and flip parity.
Load the following packets in pairs from one run, beginning in slot zero.
Reserve the first scale slot before the burst. Publish the scale, test
the previous tensor completion and transpose the two channel vectors.
Complete the wait before overwriting the tensor input. Reserve slot one's
scale only after handing off slot zero. Both packets in this pair have
the same parity. Toggle parity after each pair and use slot zero alone
for a final odd packet. Advance the persistent counter by the actual
packet count, including visits by exhausted ranks.

The expansion group releases raw and scale slots after capture. Compute
the first coefficient fragment before waiting for panel reuse. The
issuer joins the eight value and expansion warps, issues value and mass
operations and commits once per packet. Alternate the two operand slots
across records. Wait for the final completion before publication.

Use the CTA-local 16-byte line for every matrix descriptor. Strip the cluster
rank from the panel, selector and read-image addresses before adding any
line offsets. Keep the full mapped addresses for publication and barriers.

Bind the value and mass instruction words and the descriptor origins
at phase entry. Add the destination and selector displacement per run.
The expansion pair starts at the current slot. Its second packet crosses
a lap exactly when the first uses slot one. Each repeat derives enable
masks from the bank lengths. FoldIssue::forward issues up to two mass
steps on the first channel slice. Exhausted ranks still contribute zero and join the handoff.

For leading width H and split S a thread visits L = min(H,S)/8 octets
per outside tuple. To distribute adjacent K rows over bank groups, form g = k XOR (k >> 1).
Rotate 16-byte vectors by r = 16 × (g AND floor((L−1)/2)).
The octet at visit j has offset (8j XOR r). Add the assigned leaf cut and
tuple × H for the destination. The panel advances 64 bytes per leaf.
An eight-byte visit takes one LDS.64. Use LDS.128 for each complete pair.
For a 32-leaf output use Expansion::panel_vectors to form the two
displacements 64 × r and 64 × (r XOR 16). Add the common destination
and slot offset to each. The absolute panel address can start in either
half of a 2 KiB span. Test both directions at shifted arena origins.
The leading input has its own vector alignment and byte pitch.

A forward lane spans at most two tuples. A changing digit starts at
an even byte, so both selectors address the same aligned four-byte
word. A single permutation selects the two bytes. Update FP32 prefix
products only where faster digits wrap. The compact backward scans
retain their eight-byte loads.

Widen each octet at its first consuming store. Only a leading pair
covering two tuples needs to stay live after its first stores. The largest
rank span is 64 leaves. Each lane handles at most 32 leaves.
The minimum leading extent of 16 bounds the number of tuples by two. The same rounded panel supplies mass.

### State and publication

With physical row p within a quarter the channel is

    8 × ((p >> 1) AND 3) + 2 × (p >> 3) + (p AND 1).

At each state boundary permute fold coordinates into the storage order.
Use the [mirrored page geometry](../../specs/state/format.md#value-layout) for
every address. Load the three parts of a channel in batches of eight leaves.
After conversion the current TMEM store frees those input registers for the next
batch. At exit process four leaf columns per thread, then reduce the absolute maximum across each 32-channel group.
Quantize the current quartet before prefetching the next while storing the current
mantissas and exponents. Only the low mass partial receives the entry value.
The other partial starts at zero. For full-row fold at N=16 and N=32 combine rows eight lanes apart.
At N=16 only lanes 0 through 7 own the combined result, at N=32 those with bit 3 clear.

For full-row fold at N=64 separate the two eight-token updates by four columns. The
selector pages target column pairs (0,1), (2,3), (4,5) and (6,7). Visit pages 0 and 2 at N=64. Each step uses the same coefficient
panel as the corresponding value update. At capture, add the high four columns
of the loaded octet to the low four in registers. Publish columns 0 and 1 at N=64. Never write the combined result back to TMEM.

At N128 use a whole tensor column per leaf offset, two full banks,
and selectors 0 and 2. All four ranks publish the two live mass columns
for their 32 rows. Split the value columns between groups t and t XOR 2
at offset 64. Preserve whole intervals for state import and export.

For publication, convert the source rank and fold index to physical level
coordinates. Split these into the destination rank and read index y. Each
worker lane binds 64/S routes at entry. One pair of words names the value
row and ready barrier, and a third word names the mass octet. Use the
mapped cluster addresses for a distributed group.

Use a 2S-byte MN-major swizzle. Let L = S/8, T = min(R, 32768/(SL)),
t = floor(y/T) and k = y mod T. In 16-byte lines before swizzling,

    value = Ly + floor(c/8)
    mass  = 4096 + L × (floor(t/L) × T + k) + t mod L

XOR the line with its bits above the low three, masked to L−1. The descriptor
starts at the image base plus Ly lines with stride S and leading offset
4096 + t mod L − LT × (t − floor(t/L)). Advance the segment for long stripes.

For an octet of leaves per thread use four BF16 pair conversions,
four XOR-one shuffles, four byte permutations and four routed word
stores. Issue the next tensor capture before storing the current results.
Each capture covers eight leaves. Publish each live mass in the low
element of a full vector store with seven zeros. Guard local boxes by
the true leaf count.

For a distributed image, the receiving worker leader grants each peer
one arrival on its free barrier after the local phase join. CTA initialization
arms the first transaction. Rearm on later visits before granting access.
All senders wait for this visit's credits, including on the first visit.
This covers the case where another CTA is still using its image for fold.
Local images need only the worker join. All 16 ranks publish and arrive.
The first dependent MMA or empty close acquires image readiness. After
the last read, a worker-only join returns the image to fold. End the last
fold with the same join before export, without another image transaction.

### Read stripe

Matching ranks in three groups own 32 tokens, one per lane. Digit and
drain warps resolve their IDs independently. The expansion warp needs
only the prepared quarter word per record. Each page header holds the
common source and output origins. Logical quarter q maps to physical
rank q XOR (2t). For a 60-token stripe in team 1, ranks 2 and 3 own 32
and 28 tokens. The issuer owns quarter three even when empty.

Identity runs contain only complete stripes. For explicit IDs the page
holds up to four aligned stripes of eight packets. The line permutation uses
packet bit two, so the quarter and lane select a fixed word within a stripe.
Bind its byte address once per page and advance by 256 bytes per stripe.
Keep the active row count and term scale through the drain.
A missing rank skips digit loads and reduction but initializes
each visited input to zero on first use and takes every handoff.

Bind the projection, input base and result at phase entry. An explicit page
contains a single term. An identity page contains one run. Retain the transfer
maps through the page. Keep the stripe and band counters independent.

Read the first transfer coordinates from the record. Advance one band
entry at a time in expansion. The digit rank visits only changed
landings. Worker::prepare binds their period in bits 16–31 of the read
control word. The low byte still gives the image segment shift and the
next byte gives the raw ring depth.

For a digit with extent 2^e starting at bit s of K, an aligned tile origin
leaves e low bits available. Bits s+4 through s+e−1 control the 16-byte
transfer origin. ReadLanding::period combines those bits across digits
and discards the bits below the band stride. The lowest remaining bit
toggles at each new landing, including every wrap of a slower bit. The
tile size supplies a sentinel when all bands share one landing.

Keep capture registers across the page. Every active stripe starts with
a new landing. At K = 0 recompute every prefix before
use. On a new aligned X panel wait for its transfer and capture the leading
bytes and complete 16-byte outside rows. Return
the raw credit before selecting octets for subsequent bands. Predicate
each load by row and projected width.

Keep an absolute K cursor in Worker::expand. ReadBand::factors selects
the last outside digits with one permutation. The batch width divided
by leading width selects one, two or four tuples. When the fastest
parent stride spans the batch, every tuple shares its FP32 parent.
Otherwise refresh each affected parent in order before consuming it.
Form the additional K offsets only in the branch that needs them. Bind
the next descriptor position inside the issuing rank.
Use FoldTiles::read_steps to limit the batch to four K=16 operations. Each
dense K=16 operation consumes eight columns. A full batch covers four steps
and fills the allocation with two 16-column stores. An active rank probes
input reuse after forming the factors. Overlap the probe with the independent
multiplies, vote on the result and suspend on a miss before the first store.
Empty ranks wait directly for input reuse. Reuse the same register fragment
for the store at offset 16. The second half uses the
same factor only if the leading vector spans both halves. A 16- or 32-leaf
band uses one store. Empty ranks clear their full input allocation on the first batch.

After the stores complete, the four expansion ranks rendezvous once.
The first issue takes the image and the preceding result release. Issue
the first K=16 step, predicate the second and guard the last two together.
For S channels, step j uses input offset 8j and adds 2Sj lines to the
state descriptor. Advance the descriptor once per batch. At a segment
boundary the value plane has advanced by the box volume in lines and
the mass plane by one. Apply their difference to the leading field.
Commit one input release and flip its phase. Only the separate stripe
completion enables capture.

The BF16 bit pattern formed by placing byte b in the low eight bits is
exactly b × 2⁻¹³³ for all 256 byte values. Scale the rounded read unit by
2¹³³ once on the host and multiply outside bytes in product order. Every
nonzero intermediate before this exponent shift is between 255⁻⁴ and 1/255,
up to FP32 rounding. After the shift the range is approximately 2¹⁰¹ to
2¹²⁵. Both FP32 and BF16 round identically under this change of exponent,
and zero stays zero. Eight packed multiplies per step recover the specified
coefficients. Fold uses the unshifted writer product and exact byte conversion
because the caller's writer scales have no such bound.

Read each live sixteen-row block in one batch across the channel share. For lane l
in block h, the token is 16h+(l mod 16). Group j gives four adjacent channels
at offset 8j+4 floor(l/16). Use a split-half tensor load for each group.
The same addressing on the mass octet puts the denominator in the first word
of lanes 0–15 on slice zero. Bind the valid vector count at phase entry.
Hold four or eight vectors per lane. Return the result credit after the final
tensor capture, before global additions from that block. Scale by the
token’s read product. Dispatch once over the valid prefix with fixed offsets
for each vector. Empty lanes skip every update.
Each digit rank advances as far as its raw ring and published pages allow.
The drain never waits on a future transfer.

### Compiled guards

Check the two phase-record loads outside each page loop. A full value
pair issues six global loads before the first scale store. Inspect each
scoreboard's first wait. The first scale store should depend only on its
scale load. Publish the first scale before waiting for vector data at the
transpose. Keep the second packet independent through the first handoff.
On the single-packet edges check three loads and exactly one handoff.
For a 64-channel share check all eight data vectors arrive in registers
before the result release and only one mass vector is read on slice zero.
Check that the last capture precedes the release and that the issuer
can begin the next stripe before the remaining reductions finish.
Inspect register pressure, local memory, convergence and independent load
scoreboards in every depth and share. Compare active visits rather than
adding alternative paths. Price worker-only phase joins and all image credits.
