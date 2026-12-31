# Blackwell carry layout and scheduling

The [planner](../../specs/kernels/carry_plan/blackwell.md) publishes a fold box, a read box and their traversals.
The [carry](../../specs/kernels/carry/blackwell.md) holds its fold box and channel slice across
all windows. Four producers each own a queue. Each four-warp worker consumes one queue.
The workers import any entry state and cooperatively capture the old state at fold entry.
They update FP32 state and reduce the snapshot's read stripes, concurrently or in that
order according to the plan. They export the final state when requested.

## Shared carry components

The headers under `csrc/fsla/src/common/carry/` define the instruction and packet formats,
page credits, projected mask walk, digit transfers, expansion, fold issue, physical state mapping,
publication credits and channel transpose. The planner uses the same package for level ranking,
visit probabilities and range reductions. It owns the scoring policy and the final plan.

The Blackwell kernel owns its launch operands, stream assignment, phase transitions, pipeline
layout and completion order. Its physical storage uses the [resource helpers](../pipelining.md#sharing-a-resource).
A page credit, an operand completion and a turn on a shared result advance on different events.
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
Lane 16h+4s+i reads word i from plane h of record s. Carry the page base
and the XOR of its two possible addresses across visits. The slots have
different strides. Precompute the XOR once for both endpoints.

For visit p select slot p mod 2 with parity floor(p/2) mod 2. Reserve
against the opposite free parity. The producer loads both halves of its
packet before reserving the page. It stores records, header and valid
vectors, orders the writes, synchronizes its warp and publishes once.
A reader waits on ready, reads count and holds one word of the record
plane in each participating thread. It reads explicit IDs directly from
the slot. The four ranks each synchronize locally and return one arrival
at the common release point after consuming the page. A close has no
payload. It follows the same acquire, release and advance path.
Never reset the cursor between phases or at a window boundary.

Place half h of packet c at vector index 2c + (h XOR ((c >> 2) AND 1)).
The two halves of adjacent packets remain within their own 32-byte
range. Eight consecutive publishing lanes hit distinct bank quartets.
For a fold, a group of four lanes reads a single pair of IDs. Select
packet (local repeat << list shift) + first bank list. For readout, use
the run reference plus stripe and logical-quarter offsets. Lane p reads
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

The first four warps each produce one stream. Worker t comprises warps
4+4t to 7+4t. Only the fixed issuer waits for all 128 participants at
the operand handoff. The other ranks arrive after ordering stores.
The last tensor consumer commits to the stage's completion barrier.
Read and fold carry separate stage counters. Advance the raw parity only
for a real transfer. Keep it across both phases. A TMA landing can be
refilled once the rank has captured its inputs and ordered the reads.

The page slot, raw landing and tensor inputs have independent lifetimes.
The next page can be written during numerical work. Never wait for it
to finish the present instruction. Acquire the image before the first
dependent read MMA or at empty close. Capture the last stripe after
its final commit and join the worker before reusing read storage for fold.
Concurrent workers 0 and 1 fold intervals of matching parity. Workers 2
and 3 read with local indices 0 and 1. Each producer visits only its assigned
phase and emits one close per window containing that phase. In sequential
mode all four streams visit fold then read, retaining their physical epochs.
When sequential fold clears padding on slice zero, all four ranks join
after the padding stores. An empty fold skips its usual operand handoff,
so a rank could otherwise overwrite another rank's subsequent read landing.
A fresh first window only folds. All subsequent windows and the first
window of a continuation begin with cooperative publication.

## Storage and register grants

640 threads share 96 registers per thread, a maximum of 61,440 registers.
The launch uses the card's shared tile budget. The layout must fit within
224 KiB. Keep the first 112 KiB for the 16 KiB control prefix, 92 KiB image
and route reservation and 4 KiB selector and coordinate area.

Starting at 112 KiB allocate 1,536 bytes per team. Offsets 0 and 128
hold four 32-byte rank records each for fold and read. Offset 256 holds
the second page. Pad 96 bytes at the end. The first page remains in the
control prefix. Sixteen lanes prepare the phase records before the entry
rendezvous. Each rank reads its own two vectors at phase entry.

| Phase | First vector | Second vector |
|---|---|---|
| Fold | Panel, landing, coordinates, raw barrier | TMEM input, completion base, bank, first list and stride shift |
| Read | Landing, coordinates, raw barrier, partial | TMEM input, completion base, logical quarter, segment shift |

Start operand arenas at 118 KiB. Use B=128/S banks, N=min(F,2S) and
span=max(8,NB/4). Reserve 64 times the projected pitch for fold digits.
Two ranks may project N digits on eight rows. A panel uses 128N bytes
except at N128 where two banks occupy 8 KiB. Include both panels and the
raw landing in the fold footprint. Read needs max(4096,128 × band pitch)
bytes. Limit projected words to 28 and the band to 128 leaves.
For concurrency allocate two fold footprints followed by two read footprints.
For sequential execution take the larger footprint per group, adding
4 KiB to the last group's read footprint before taking that maximum.
Fold needs at most 26 KiB and read at most 20 KiB per group. The totals
are at most 210 KiB concurrent and 222 KiB sequential.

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

Fold and read use the same transfer primitive. Outside panels take 16 bytes
per row, so a gather group has a 128-byte stride there. Only the final panel
needs a variable stride. For fold, use the transfer's retained landing addresses
and the origin displacements to bind expansion. For read, bind the lane's row
and leading address once for its stripe.

At CTA setup compare consecutive aligned read coordinates within a tile.
Store a reuse flag in bit zero of the origin word. The selectors retain the
low three bits of each digit. Start each stripe with a transfer and retain
its raw bytes while all aligned coordinates remain unchanged.
Continue visiting the band table for byte offsets and selectors. Otherwise
move X and start the next transfer immediately after capturing the previous
band. Select handles before the group loop. For every four active rows load one shared vector of signed coordinates
before forming the landing addresses for the group. Issue all levels against
it. Inspect the back edge for four R2UR transfers and
one gather per level. A wide address calculation in that loop pays once per request.
The width, offset, traversal and tail remain data. Only the level count controls
the number of issue sites.

Reserve 512 TMEM columns. State occupies 0–255 and metadata 256–263.
Group t owns a 16-column input port at 264+16t, used as two fold stages of K = 16
or one read stage of K = 32. For W workers in the phase use P = min(W,128/S)
partial slots. Read partials start at 328 + (S+8) × (i mod P) for
phase-local index i. The quarter assignment still uses i, including when
the partial is shared.
Mass octet i starts at 504−8i. At S32 in sequential mode, rank-local
vectors of the last group's newly folded mass overlap its read result.
Save them after fold completion and restore them after the last read
capture. Join the group before new fold writes or state export.

### Alternating accumulator ownership

Only a sequential 64-channel call has more workers than result slots.
Pair workers 0 and 2, and 1 and 3. Each pair has a four-arrival barrier and
one close word. The low worker takes phase zero. The first K batch prepares
its private input and joins the four ranks as usual. Only its issuer waits
for the pair turn, directly before writing the accumulator. A rank signals
once after completing its final tensor load, before reducing the final part.
An empty rank signals after the last commit. Keep the turn through every
K step of the stripe. A worker cannot take another turn until all its ranks
have reached the next operand handoff or joined at close.

At read close the four ranks join. Rank zero passes empty turns if its
peer has more stripes. On an empty low turn mark the close word as one.
On an empty high turn seeing one, acknowledge with two and pass the turn
back. The low worker observes two, clears the word and retains phase zero.
The close word is touched only during close. Both sides finish the protocol
before the next version can reuse the image. Check both-empty, uneven and
alternating tails as well as the balanced path.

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

A fold run of five rounds starting at stage zero visits 0,1,0,1,0.
The next begins at stage one. Bind the first pair and issue its value,
scale and digit transfers. Bind the expansion rows, descriptor and scale
supplier, then load the next ID pair. For each round probe stage reuse,
broadcast the current scale and transpose all eight value words into
publication registers. Refill the original registers with the next values
and scale. Capture the current digits before refilling their landing, then
request the following ID pair. Wait for operand reuse at publication.
Keep the refill pending through the current commit or peer arrival.
The next round's scale broadcast is its first consumer.
Keep the list ordinal and page-local packet index distinct across cuts.

Keep the projection fixed through one run. Bind the digit and completion
barrier addresses, coordinate store address and predicate, tensor destination,
scale source lane and expansion token before entering the repeat. Each level
retains its selected handle, X coordinate, landing base and four-row stride.
Compute the transaction size from the live group count times the sum of the
four-row payloads. The landing stride includes alignment padding.

Use the CTA-local 16-byte line for every matrix descriptor. Strip the cluster
rank from the panel, selector and read-image addresses before adding any
line offsets. Keep the full mapped addresses for publication and barriers.

Bind the value and mass instruction words, panel lines, destination and
selector origin at run entry. Each repeat derives its enable masks from
the four list lengths. Advance only the descriptors that change in the
mass loop. The priming trip has no capture to publish. The later trips
initialize their capture before its first use, including for empty ranks.

For leading width H and split S a thread visits L = min(H,S)/8 octets
per outside tuple. To distribute adjacent K rows over bank groups, form g = k XOR (k >> 1).
Rotate 16-byte vectors by r = 16 × (g AND floor((L−1)/2)).
The octet at visit j has offset (8j XOR r). Add the assigned leaf cut and
tuple × H for the destination. The panel advances 64 bytes per leaf.
An eight-byte visit takes one LDS.64. Use LDS.128 for each complete pair.
The leading address is aligned to 8L before rotation, so XOR on the
rotated address selects another vector in the same range.

Each outside projection fits a single aligned eight-byte load per token.
Bind its byte selectors as eight nibbles per run. For tuple t, the selector
is the assigned byte offset within the octet plus the projected part of tH.
Extract it with PRMT and multiply from the slowest outside digit toward
the leading vector. Keep up to D−2 FP32 prefix products in registers. A
digit at shift s changes only at multiples of 2ˢ leaves. Start at zero and
refresh each affected ancestor before its child. The lane's range is
power-of-two aligned, so this rule also applies from a nonzero leaf cut.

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

Reserve the single image before writing. Concurrent pairs (0,2) and (1,3)
join on barriers 13 and 14 before capture and again before source reuse.
All four groups publish intervals congruent to their group modulo four,
except for the N128 split above. Each of 16 ranks arrives once. Use byte
completion for distributed stores, including self stores. In sequential mode
a four-rank team protects its own sources. Fold is free to update after
local capture. The first dependent read MMA or an empty close observes
image readiness. Retire eight reader ranks in concurrent mode or sixteen
in sequential mode. Rank zero of the first reader rearms distributed
arrivals before returning credits. The final image needs no return.
Join concurrent pairs before any helper exports the owner's last update.

### Read stripe

A rank owns 32 tokens, one per lane. Each lane supplies its scale and
transfer coordinate and expands both 16-leaf vectors. For 60 tokens with
local index 2, ranks 2 and 3 own 32 and 28 tokens. The issuer owns
logical quarter three even when empty.

Identity runs contain only complete stripes. Bind explicit IDs only for a
list with a payload. Keep the active row count and term scale through
the drain. A missing rank skips digit loads and reduction but initializes
its input to zero on the first batch and takes every handoff.

Bind the read tile width, band width, step count and result gate at phase
entry. Pack the map indices into one word, one byte per level. Unpack at
the record that selects the rectangle or gather handles. Keep the page
and stripe loops free of route loads.

Read the first transfer coordinates from the record. Advance one band
entry at a time. On a new aligned X panel wait for its transfer and
capture the leading bytes. Retain them, including the widened first
16 bytes, while the landing is unchanged. Capture outside words and
selectors at every band. Start the next changed transfer after capture.
Predicate each leading load by row and projected width.

In `Worker::read_run`, keep one absolute K cursor. An outside digit's stride
is the product of the faster extents. Refresh an FP32 prefix only when
the corresponding faster digits wrap. The first outside stride gives
the full leading width even across register bands. A pair of 16-leaf steps
at width 16 selects two adjacent bytes in one permutation and scales the
same leading vector twice. Only a parent of stride 16 can change between
the two halves. Wider vectors reuse one factor through both 16-leaf steps
and through the next pair when the width is 64.

Test the private input's reuse with a nonblocking probe before expansion.
Vote on that result after the fragments are in registers. Only a failed
vote takes the suspending wait. Then store 16 words together or
eight words for a single 16-leaf step. The first dependent issue takes the image
and any shared result turn. The issuer starts at the descriptor seed
and advances by the number of lines consumed. A stripe can cross a
segment only at full segment width. At that boundary the value plane
has advanced by the box volume in lines while the mass plane has
advanced by one. Apply their difference to the leading field.
One commit follows the batch. Flip input parity at every visit and
wait for the final batch before capture.

The BF16 bit pattern formed by placing byte b in the low eight bits is
exactly b × 2⁻¹³³ for all 256 byte values. Scale the rounded read unit by
2¹³³ once on the host and multiply outside bytes in product order. Every
nonzero intermediate before this exponent shift is between 255⁻⁴ and 1/255,
up to FP32 rounding. After the shift the range is approximately 2¹⁰¹ to
2¹²⁵. Both FP32 and BF16 round identically under this change of exponent,
and zero stays zero. Eight packed multiplies per step recover the specified
coefficients. Fold uses the unshifted writer product and exact byte conversion
because the caller's writer scales have no such bound.

Load the output in 32-channel parts and the mass octet only once on slice zero.
Bind the transpose lane at the drain to keep its shared addresses out
of the expansion loop. Transpose eight channels at a time through 1 KiB
of the rank's retired landing.
Store vector h of row r at 2r + (h XOR bit 2 of r). In turn t, lane l reads
the vector for row 16t + floor(l/2) and half l mod 2. Keep both turns in registers
until all four channel groups are transposed. Bind both global row bases
once per stripe. Each lane selects zero rows, a prefix of the first
row, or the same prefix of both rows. The second row can be live only
if the first is live. Each part has up to four eight-channel groups.
Use fixed vector offsets from the row bases and guard mass separately.
Retire the last capture even when its entire channel part is padding.

### Compiled guards

Check the two phase-record loads outside each page loop, the pending value
loads ahead of the current commit, and the operand handoff before reuse.
For a 64-channel share keep one 32-channel part in registers at a time.
Check that the two parts use fixed offsets and only the first captures mass.
Check that the last capture precedes the turn arrival and that the other worker
can begin issue before the remaining reductions finish.
Inspect register pressure, local memory, convergence and independent load
scoreboards in every depth and share. Compare active visits rather than
adding alternative paths. Price both pair joins and all image credits.
