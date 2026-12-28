# Blackwell carry layout and scheduling

The [planner](../../specs/kernels/carry_plan/blackwell.md) publishes a fold box, a read box and their traversals.
The [carry](../../specs/kernels/carry/blackwell.md) holds its fold box and channel slice across
all windows. Four producers each own a queue. Each worker consumes two queues per phase. It imports any
entry state, captures the entry image for each read, reduces its assigned stripes, folds
the writers into persistent FP32 storage and exports its share of any requested exit state.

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
The planner and allocator use T for every operand and for the workspace, including the final partial window.
For example, 40 real tokens require 64 positions and two mask words per masked digit.

The worst-case layout in `common/plan/carry_plan.h` starts with a 384-byte record for both boxes, traversals,
publication group and range bases for up to 16 terms and one writer at four levels. Each base counts digits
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
Within each group a lane owns a prefix with log volume 4 through 11. Any longer
prefixes duplicate the final volume. A three-round butterfly finds each side's minimum independently.
A ballot on equality chooses the first lane, so an equal score retains the smaller tile. The full warp
then chooses the largest nonnegative benefit, with the first matching group breaking ties.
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

## Producer and worker execution

Use the [instruction contract](../../specs/kernels/carry/blackwell.md#instructions-and-services).
The single-producer queue is the only producer-to-worker handoff. The producer does
not compute hardware addresses for the worker. Each lane advances one page epoch across both phases, including each close.
One immutable per-CTA traversal binding is visible after initialization. After that a
producer can proceed all the way through a window without waiting on another producer.

### Independent mask batches

Give lane l token positions 128l through 128l+127 of each list. Mask word j is at
4l+j relative to its window. Select the original mask for extent one and the planner's
projected mask otherwise. The plane row is writer times ceil(tokens/32) plus the absolute
word position. The column is the origin plus the tile coordinate on that axis, in units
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

### Publication and snapshot

Each of four streams has one 1,184-byte slot. Reserve a 144-byte control block,
a 1,024-byte payload and a 16-byte credit. Each 32-byte instruction occupies the
same slot in two four-element vector planes. Thread 16h+4s+i snapshots word i
of plane h for record s. The worker retains one control word per thread and
broadcasts only the fields its rank consumes. Fold delivers one record per run.
Read delivers one contiguous range per list per page. At most four lists
contribute, regardless of how many stripes the page covers. A full identity
run advances its Y origin through as many as 32 stripes without ID loads.

For W consecutive lists, stage 1024/W IDs per list. Clip each range to the
page of 512 IDs before assigning the output record index by ballot. Full-window
identity lists publish separately. First and last stripes of different lists
cannot share token positions. A partial last window always supplies explicit IDs.

For packet p and eight-ID half h the
physical 16-byte line relative to the payload is

    32h + (p XOR (((p >> 2) XOR (p >> 4)) AND 3) XOR (4h)).

A producer first copies its live packet into two private vectors. Reserve the delivery
at the first conflicting store, order all writers, publish once and advance on close as
on data. Fold and read share the same FIFO and ready epoch within a lane.
The free barrier counts four arrivals. Each worker warp returns one
after its snapshot. All four producers emit a close after every phase they
enter, including empty phases. The following
page can be prepared while the four warps execute from their snapshots.

The worker distributes each packet's eight packed words over eight lanes. For a
fold stream with L lists per round, every worker takes its assigned bank of round i. Lane 8r+k holds word k of local repeat i = 4j+r in register j.
At phase entry bind the first packet column for that lane and the stride of
4L columns between registers. For a nonempty packet bitmap, divide the highest
occupied column by 4L to get the last snapshot register for this page. Stop
there even if the page has space for more packets. Predicate each individual
load by its own bit. Identity references use no packet.
The repeat loop indexes the private snapshot by i. For local repeats 0 through 7
select the first or second word. Later repeats select one of the other six.
Only live explicit packets need a shuffle to supply both adjacent token IDs to a
four-lane value group. Each read rank takes two packets per stripe, retaining
its token ordinal through every K=16 step. Full identity records supply consecutive IDs.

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

Trace one token through each projected band. Each rank has 32 rows. The same
thread forms both K=16 vectors of a pair for its token. A 16-digit leading
vector can need two distinct factors. A longer leading vector reuses one
factor. Count both thread evaluations and issued warp instructions.

For a field shared by workers, compare the cost of deriving it in each warp with computing
it in the producer and snapshotting it with the page. Include producer arithmetic, bytes,
stores, loads, broadcasts, register lifetimes and any change in page capacity or backpressure.
Keep worker-local progress and physical barrier generations out of the logical instruction.
For a field shared by many instructions, charge a phase or CTA binding over its actual uses.
An issuer-only field needs no copy in other warps.

### Resource lifetime

Separate the resource owner, physical depth and visit parity. For sequential use j of
a private shard of depth D, the slot is j modulo D and its parity is floor(j/D) modulo
two. Wait for free at opposite parity and ready at current parity. Count only actual
transactions. An armed zero-byte arrival is a transaction. Never recycle the slot
because the instruction ended. A modulo address by itself cannot arbitrate a shared
writer. Keep page, operand, raw and image counters independent. Carry them across
fold/read boundaries. Preserve a single writer and the full fixed participant set
throughout each generation.

| Storage | Admission and publication | Last use before reuse |
|---|---|---|
| Mask and ID staging | One producer owns the projection and compacted IDs | Last private load of the data needed for publication |
| Delivery page | Producer takes the free credit before its first store and publishes the completed record and payload | Every assigned reader has snapshotted its references and IDs, including the close handoff |
| Transfer coordinates | Rank writes the coordinates and orders the warp before the elected issuer reads them | Issuer has consumed the coordinates and the warp can safely overwrite them |
| Raw digit landing | Rank issues TMA after the prior readers release the bytes. Wait for transfer completion before capture | Final source load into private registers and warp ordering before refill |
| Tensor input and shared coefficient panel | Each writer waits before its first overwrite. Publish after stores, tensor waits and proxy ordering | Hardware completion of the final consuming MMA, including mass |
| Persistent state | Single owner initializes or imports it. Protect each version before its first destructive update | Last required exact capture, including any requested export |
| Published image | All sources have reuse credit. Each receiver observes local arrivals and the expected transfer bytes | Final tensor read has completed for every consumer. Empty streams also retire |
| Read partial | One issuer initializes the stripe and orders its updates | All assigned ranks have captured the result before another stripe overwrites it |
| Transpose scratch | A rank takes the retired landing of the current stream | Last vector read and warp synchronization |

Worker t owns streams t and t+2. Use two statically indexed heads and two
read cursors. One trip primes the first head, executes the pending second
head, primes the second head and executes the first. Only the second head
can cross the back edge ready to execute. Skip a closed stream's future
primes. Its sibling may run alone. Each successful prime covers one whole
fold run or read stripe and claims no operand port. Keep the decoded read
record through all its stripes. Initialize the heads once per phase because
the snapshot leaves unused ID columns untouched. A skipped prime can never
reactivate an old head.

Keep each stream's page and raw-transfer parity in its own register across
windows. Keep operand visits with the physical worker across both turns.
A close advances only page parity. A zero-row rank with live peers still
advances each operand visit. Bind fold geometry, packet layout, tensor base
and value strides at phase entry. Read binds both private landing projections,
tensor-map bases, the segment and K batch width at phase entry. Only the
addresses and fields selected by the actual run need to vary between heads.
A blocked page acquisition can delay its sibling. Progress relies on independent
producers and release at snapshot, including for a close.

For each storage class, trace the old reader's release, new writer's admission,
publication and consumer wait in order. Check the first visit and wraparound, an
empty phase, an odd tail, a delayed producer and a delayed reader. If the required
readers change, prove how the last old generation excludes the next writer. An
unused slot requires no fictitious transaction. A page snapshot releases the page
only. Any separate object it references must stay live until its own readers finish.

Keep register buffers separate from SMEM depth. A second value bank permits prefetch
of the next packet while the current packet is in use. A raw digit landing is free
immediately after its final completed register load and required ordering. Start
the next TMA before the end of the current expansion when all remaining inputs are
private. The operand ready arrival requires complete SMEM writes visible to the
asynchronous proxy and complete TMEM stores. Its matching hardware completion covers
all consumers. A later A or B store waits at its first overwrite.

Reserve barrier zero for the CTA. For worker t and operand stage j use
1+2t+j. Rank t waits for all 128 threads, then its elected lane commits after
both value and mass or the last read step in a pair. Other ranks only arrive.
Keep two physical stages for each phase across streams and windows. Query reuse
with a nonblocking test before private work and suspend only at the conflicting
store. The last commit covers earlier work by the same issuer.

Use 9+t to join four ranks after import, after the read drain and after clearing
selector padding when present. The two workers have disjoint operand ports.
Each publishes both streams before its four image arrivals. All eight ranks
participate even when their streams have no work.

## Storage and register grants

A CTA has 384 threads and 224 KiB of budgeted shared storage. At 168 registers
per thread the entry reservation is 64,512 registers. After the entry rendezvous,
warps 0–3 release to 96 and warps 4–7 and 8–11 acquire 192 per thread.
This uses 61,440 registers across three warpgroups. Neither phase changes the grant.
Inspect the register allocation instructions and the live ranges separately.

The first 16 KiB contains four independent 2,176-byte ID staging regions, four
delivery slots, traversal data and barriers. After the dependency wait one lane
of warp 3 copies the 48-byte route into this prefix. The entry rendezvous publishes it
before any worker binds a run or stripe. Reserve 92 KiB for the read image and its routes. The 32-channel
layout uses 80 and 12 KiB. The 64-channel layout uses 72 and 6 KiB. Keep the
next 4 KiB fixed for narrow selectors and control. Reserve 128 bytes
of coordinate scratch per stream and rank after the first 1,024 bytes of selectors.

At entry use up to 64 immutable band entries of four words each, 64 low
descriptor words, 16 vectors of fold rank origins and the phase layouts.
The first segment seed includes the image base line, the start K position
and the leading offset. The upper descriptor fields are fixed for each share.
Advance the low word by 2S lines per K=16 step within a segment. Reload a
seed only at the start of another segment. Keep the term and output Y origins
in the read record. The value plane interleaves heads, so the worker derives
the current value row from the CTA's separately prepared value origin.

Divide the remaining 112 KiB between two workers. Project the fold rank span
and candidate read band onto each level. Charge at least 32 bytes per level
per row. Use the longest read band between 16 and min(128,R) fitting 28
packed words. A fold panel costs 128N bytes below N128 and 32bN at N128
with b = 128/S. Two panels share the arena with one raw landing per
active context. A landing holds 64 projected fold rows. Allocate the second
when more than two streams own intervals. Overlay the fold allocation with
two read landings, each holding 128 projected rows and at least 4 KiB.
The larger allocation sets the worker stride.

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
and issue all levels against it. Inspect the back edge for four R2UR transfers and
one gather per level. A wide address calculation in that loop pays once per request.
The width, offset, traversal and tail remain data. Only the level count controls
the number of issue sites.

Reserve 512 TMEM columns. Persistent FP32 values use columns 0–255, sparse metadata 256–263.
Worker t has a private port at 264+32t. Fold uses two eight-column slots
and read uses two sixteen-column slots in the same port. A read partial
starts at 328+(S+8)t. The largest ends before column 472. The four stream
mass octets start at 504−8s, so even overlapping phases keep mass intact.

For an operation with b banks, warp rank q owns bank q mod b and
channel fragment floor(q/b). It supplies 32 channels. Let the rank span be max(8,Nb/4). For an explicit list on
a two-rank bank with two contributing ranks, use the bank origin for both
projections and stage eight rows per rank across the full bank. Rank part s
takes physical K positions 8s+t and ordinal 2t+s for t from 0 through 7.
Give each rank's distinct tokens their own lanes. Distribute remaining lanes
by halving contiguous leaf ranges in traversal order. For example, splitting
a token four ways across extents 2 × 2 × 16 (slowest first) assigns one
16-leaf subtree to each lane. If the slower axes are exhausted, split the
leading vector in octets. The last cut is max(8, rank span / 2). At span
eight only lanes 0–15 capture and write coefficients.

Map physical lane l to u = l XOR ((l AND 6) << 2). When the smaller of the
projected leading width and last cut is 16 or 32, also XOR (l AND 4) << 1
into u. Use u for K, token row and leaf cut. Its low three bits still cover
the eight panel store bank groups. In a paired bank, bit three selects
adjacent spans. Bit four selects the two halves when the span exceeds eight.
Keep the original lanes for values, scale suppliers and coordinate stores.
Same-word reads within a warp allow shared-memory broadcast. The two ranks retain distinct channel fragments
of both token parities for the value transpose. All other projections start
at the fragment index times the rank span within the bank. Ranks beyond the leaf extent supply
only values. Each participating rank stages the current digit panel
privately. Rank t of worker t issues both phases.
This assigns issue across physical ranks while leaving each chain fixed.

The fold coefficient offset for an eight-leaf vector uses 16-byte lines.
With two interleaved banks use
32 × floor(leaf/8) + 4 × floor(k/2) + 2 × (bank parity XOR bit 2 of k) + k mod 2.
Initialize the unused tail
of both panels before mass can consume it. Match value and coefficient K
positions by the permutation 2 × (k mod 8) + floor(k/8).

## Worked instruction and lifetime checks

With a 32-channel share and a 16-leaf fold tile, batch 5 covers leaves 320 through 383. Producer 1 owns
the four lists 20 through 23. With counts 33, 0, 16 and 17, its single run takes
three rounds. The first uses both sparse pairs, the second uses both with one
bank each and the third uses only bank zero. Only the first pair is live in
round three. All four ranks participate in each generation. At N=128 a full box has two intervals. Each worker serves one live fold stream.
For a five-round run with two stages, its four ranks supply all five rounds.
The operand visits use stages 0, 1, 0, 1 and 0. The next run begins at stage 1.

Within a fold bank, lanes 12 through 15 take positions 6 and 7 together. They
read channel groups 0, 8, 16 and 24. Lanes 12 and 13 supply scale and
coordinate for the even and odd rows respectively. Under a token split,
only the matching parity supplies the coefficient input on each rank. Physical K positions 3 and 11 consume those same two
rows. A seven-token tail suppresses position 7. In the last slice of a 40-channel
call only the first channel vector is valid, but the scale for position 7 still
comes from lane 13 whenever the token exists.

Bind the value and scale bases, head count, byte stride and channel ordinals
at the start of the fold window. Keep the team's panel base and the rank's
first landing address through both turns. The other landing is one fold
pitch away. Access it only when that side actually has a run.

Derive the expansion lane once per phase from the ordinary projection.
Its width covers at least the lane split or the entire leading level,
whichever is smaller. A paired projection may extend the width, but the
minimum with the split stays the same. The run still selects the digit
layout, displacement and physical K assignment. Compute the number of
eight-leaf groups from the selected leading width and the route's split
in leaves.

A run supplies its writer origin and chooses
which scale lanes also supply coordinates. Ordinal 16
disables an owner independently of the packet count. For implicit packets form
the first adjacent ID pair once and add 16 to each halfword per turn. A live
explicit packet replaces the pair with the corresponding snapshot shuffle.
Keep the local repeat number for that shuffle. Advance a separate token
ordinal from the run's first packet in steps of sixteen. The current ordinal
controls the accumulator masks and the next ordinal bounds the prefetch.
The repeat index is warp-uniform. Keep both value loads and the scale
load together. Check that the next bank's first scoreboard wait stays after
the current transpose, at the take of that bank.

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

Widen the first four octets when present. A longer leading vector fits
only one tuple. Rotate fold input addresses between the two eight-column
slots by XOR with 24. Toggle the panel displacement by XOR with its stride.
Seed both from the worker's physical visit at the start of each run.

Bind transfer handles once when priming a run. Retain them through its last
refill. Bind the coordinate store slot and predicate from the scale ordinal at
prime and at execution. An explicit supplier writes to its scale ordinal
shifted right by the paired flag. Do not rederive ownership inside a repeat.
Keep the digit barrier address, expansion row, scale source lane, initial ID
pair, stage bases and ready ID base through the repeat loop. Only a successful
transfer wait flips the stream's raw parity.

Keep two eight-word value banks within the executing run plus a head
for the sibling stream when present. Derive the widest leading capture
from the maximum fragment divided by the number of 32-channel parts.
The lane split limits it to four 16-byte vectors at share 32 and two at
share 64. Up to six outside words survive the same refill.

Define pending values, captured storage and optional widened octets once
per run. Leaving their missing paths undefined can make the allocator reserve
fold temporaries across readout. The run-wide width selects the same vectors
for capture and publication. Refresh every selected octet from the current
packet, including when the active rows change at a tail. Masked rows
supply zeros. Only a real successor consumes a pending value.
For repeat i, use this order.

1. Probe stage reuse and issue both value loads and the scale for i+1 if present.
2. Wait for the private transfer for i when present. Capture all projected
   digits in registers. Order the warp's reads before the refill of this
   landing. Issue the transfer for i+1 when that repeat has rows.
3. Transpose i with eight MOVM instructions. Wait for reuse at the first
   conflicting write. Publish the values and expand from the private capture.
4. Order the stores and arrive at readiness. The issuer commits all consumers
   of i. Keep the pending value bank independent until the back edge. An empty
   rank contributes zeros and advances operand generations. Only real transfers
   advance the digit barrier.

### State and publication

With physical row p within a quarter the channel is

    8 × ((p >> 1) AND 3) + 2 × (p >> 3) + (p AND 1).

At each state boundary permute fold coordinates into the storage order.
Use the [mirrored page geometry](../../specs/state/format.md#value-layout) for
every address. Load the three parts of a channel in batches of eight leaves.
After conversion the current TMEM store frees those input registers for the next
batch. At exit process four leaf columns per thread, then reduce the absolute maximum across each 32-channel group.
Quantize the current octet before prefetching the next while storing the current
mantissas and exponents. Only the low mass partial receives the entry value.
The other partial starts at zero. For full-row fold at N=16 and N=32 combine rows eight lanes apart.
At N=16 only lanes 0 through 7 own the combined result, at N=32 those with bit 3 clear.

For full-row fold at N=64 separate the two eight-token updates by four columns. The
selector pages target column pairs (0,1), (2,3), (4,5) and (6,7). Visit pages 0 and 2 at N=64. Each step uses the same coefficient
panel as the corresponding value update. At capture, add the high four columns
of the loaded octet to the low four in registers. Publish columns 0 and 1 at N=64. Never write the combined result back to TMEM.

At N=128 each row selects one leaf per bank. Two banks use selectors 0 and 2.
Four banks use selectors 0, 2, 1 and 3. Combine the low and high four columns
only on capture. Only the channel-zero member of each 32-channel group stores
its exponent. Each stream has its own persistent mass octet.

For publication, convert the source rank and fold index to physical level
coordinates. Split these into the destination rank and read index y. Each
worker thread binds 128/S routes at entry. One pair of words names the value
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

Use a byte-counted arrival for the full image on distributed groups.
The receiving warp waits just before its first MMA, or at empty close,
and orders tensor consumption after publication. The first worker
aggregates local retirements and rearms the byte count before its
lanes send credits to the source CTAs. The final version needs no reuse
credit. Keep the cluster resident until all readers have finished.

### Read stripe

For 60 tokens in stream 2, ranks 2 and 3 cover 32 and 28 tokens.
Worker 0 issues from rank 0 even when that rank has no rows. An empty
rank initializes both visited operands and participates in every handoff.
Write the two K=16 vectors eight columns apart. A band of sixteen uses
only the first. Drain after the last commit and clear on the next stripe's
first step. Bind the first transfer coordinates from the record. Use the
band table for selectors and later coordinates.

Keep prefix products for the full stripe, including across band boundaries.
Bit zero of the first origin byte in the private table marks raw panel reuse.
Bit one marks a complete factor repeated within the leading extent. Reset both
lifetimes at the first band of each stripe. Each rank advances the same
operand stages even if its rows are empty.

For a 128-leaf band with eight outside tuples and sixteen leading digits,
the first two fixed outside digits contribute two multiplies per token.
The varying digit contributes eight more. With multiple varying axes refresh
each prefix on its own boundary. For the second vector of a K32 pair all
positions are 16 modulo 32, so the power-of-two boundary test can use 16.

Prime the first pair of factors at band entry or retain the shared factor
when advancing within the leading extent. Keep the current pair and prepare
the next only at a new tuple boundary. For H=64 and a 128-leaf band, offsets
0 and 32 share a factor, as do 64 and 96. The second pair of each tuple
uses the upper leading vectors. For H=16 each complete pair takes two
successive factors.

Seed the issuer input column and rank store address from the current
physical visit at stripe entry. Carry the rank’s raw parity locally until the stripe retires.
Only bands requiring a fresh transfer advance that parity. Toggle bit four of both addresses after
each batch. The full tensor allocation starts at column zero. The two
16-column slots per worker start at 264+32t and 280+32t, so the toggle
preserves the row and worker. Keep readiness and completion on the same visit.

Probe the next operand slot before forming the vectors. Hold both eight-word
operands in registers before the reuse wait, then issue two adjacent x8
stores. The K16 tail prepares and stores one vector. An inactive rank clears
a visited slot on its first use. Keep the collective handoff outside the
active-rank branch. Include the initial factor preparation in the batch cost.

Place the outside level panels in reverse traversal order. Their projected
widths fit a 16-byte transfer because the leading level covers at least
16 of at most 128 leaves. The last panel holds the leading run. Capture one
eight-byte word pair per outside level. Each band entry supplies one packed
X origin and up to three words of four-bit byte selectors. PRMT consumes the
low selector nibble for the only byte used. Apply the factors in
the same order as the panels. Advance only to the next prepared
band entry at the band boundary. A private raw transfer can start as soon
as the last capture retires. Observe image publication before first issue
or at the empty close.

The BF16 bit pattern formed by placing byte b in the low eight bits is
exactly b × 2⁻¹³³ for all 256 byte values. Scale the rounded read unit by
2¹³³ once on the host and multiply outside bytes in product order. Every
nonzero intermediate before this exponent shift is between 255⁻⁴ and 1/255,
up to FP32 rounding. After the shift the range is approximately 2¹⁰¹ to
2¹²⁵. Both FP32 and BF16 round identically under this change of exponent,
and zero stays zero. Eight packed multiplies per step recover the specified
coefficients. Fold uses the unshifted writer product and exact byte conversion
because the caller's writer scales have no such bound.

Capture the stripe in one or two 32-channel register fragments. Issue both
loads before the first transpose and load the mass octet only on slice zero.
Transpose eight channels at a time through 1 KiB of the rank's retired landing.
Store vector h of row r at 2r + (h XOR bit 2 of r). In turn t, lane l reads
the vector for row 16t + floor(l/2) and half l mod 2. Broadcast its token
and scale once. Retain the output row base across the 32-channel fragments.
Index each captured fragment at compile time and add its constant channel offset
to that base. Drain the registers in place so a second fragment never rotates
into the first fragment's register range. Guard each turn's rows and multiply the live channel vectors
by that row's scale before reduction. Each 32-channel fragment has eight
vector reductions per full warp. Guard the single denominator separately.
Rejoin all lanes after the optional drain, including ranks with no live rows.
This warp join protects the next turn from a divergent reduction tail. It
does not replace the team join before reusing the read landing for fold.

### Compiled guards

Each of the two fixed turns has a prime and a refill transfer site in
each phase. Count eight elected TMA regions in total. Each drain adds a
denominator range and two numerator ranges per captured fragment. The
two drains therefore contribute six regions for share 32 and ten for
share 64. Mass publication has one common region and one per bank. Count
five at share 32 and three at share 64. Including the matching join gives
38 and 42 convergence positions respectively.

Inspect both copies of the K loop and the fold packet loop. Check for a
single issuer per site, no stack, no collective fallback paths and no
backedge copy of an instruction head or drain fragment. Verify the pending
values' first scoreboard wait against the tensor commit. Check the next
head's scale and value loads separately from those within a repeat. The
issue order alone cannot establish the exposed stall.
