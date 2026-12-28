# Blackwell carry layout and scheduling

The [planner](../../specs/kernels/carry_plan/blackwell.md) publishes a fold box, a read box and their traversals.
The [carry](../../specs/kernels/carry/blackwell.md) holds its fold box and channel slice across
all windows. Four producers each own a queue. A team consumes one queue per phase. It imports any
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
not compute hardware addresses for the worker. Each worker keeps separate read and fold ready parities.
One immutable per-CTA traversal binding is visible after initialization. After that a
producer can proceed all the way through a window without waiting on another producer.

### Independent mask batches

Give lane l token positions 128l through 128l+127 of each list. Mask word j is at
4l+j relative to its window. Select the original mask for extent one and the planner's
projected mask otherwise. The plane row is writer times ceil(tokens/32) plus the absolute
word position. The column is the origin plus the tile coordinate on that axis, in units
of the extent. Use wide pointer arithmetic. Equal projected columns within a bundle
can share a load. Load up to four consecutive columns as a vector only when the address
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

Each stream owns one 1,568-byte slot. Place a 528-byte control page, a 1,024-byte payload
and a 16-byte ready/free credit consecutively. For packet p and eight-ID half h the
physical 16-byte line relative to the payload is

    32h + (p XOR (((p >> 2) XOR (p >> 4)) AND 3) XOR (4h)).

A producer first copies its live packet into two private vectors. Reserve the delivery
at the first conflicting store, order all writers, publish once and advance on close as
on data. One ready barrier belongs to readout. Place a second ready barrier for fold
beside the four slots. One physical free barrier counts eight arrivals. After the
snapshot each of four private reader warps returns two arrivals, or each of eight
shared reader warps returns one. Closes follow the same rule. A helper consumes
only its owner's fold queue. Its own producer can stage the next read without
altering the owner's fold generation.
The worker can run from its private snapshot while the next page is prepared.

The worker distributes each packet's eight packed words over eight lanes. For a
fold stream with G preparation groups and L lists per round, group g takes only
rounds Gi+g. Lane 8r+k holds word k of local repeat i = 4j+r in register j.
At phase entry bind the first packet column for that lane and the stride of
4GL columns between registers. Load only live columns within the 32-column page.
The repeat loop indexes the private snapshot by i. For local repeats 0 through 7
select the first or second word. Later repeats select one of the other six.
Only live explicit packets need a shuffle to supply both adjacent token IDs to a
four-lane value group. Each read rank takes two packets per explicit stripe, retaining
its token ordinal through every K=16 step. Full identity records supply consecutive IDs.

### Resource lifetime

Separate the resource owner, physical depth and visit parity. For sequential use j of
a private shard of depth D, the slot is j modulo D and its parity is floor(j/D) modulo
two. Wait for free at opposite parity and ready at current parity. Count only actual
transactions. An armed zero-byte arrival is a transaction. Never recycle the slot
because the instruction ended. A modulo address by itself cannot arbitrate a shared
writer. Keep page, operand, raw and image counters independent. Carry them across
fold/read boundaries. Preserve a single writer and the full fixed participant set
throughout each generation.

Keep register buffers separate from SMEM depth. A second value bank permits prefetch
of the next packet while the current packet is in use. A raw digit landing is free
immediately after its final completed register load and required ordering. Start
the next TMA before the end of the current expansion when all remaining inputs are
private. The operand ready arrival requires complete SMEM writes visible to the
asynchronous proxy and complete TMEM stores. Its matching hardware completion covers
all consumers. A later A or B store waits at its first overwrite.

Keep named ID zero for the CTA. Read readiness uses IDs 1–4, fold readiness
5–8, read exits 9–12 and paired fold closes 13–14. A helper can still be in
readout when the primary warp reaches its fold rendezvous, so the two phases
must use different IDs. Inactive ranks participate in the handoffs.

For a fold team with G groups, group j prepares repeat Gi+j on turn i of a run.
Count only real repeats. The primary's rank zero waits for its own group
(128 threads) and issues with the primary descriptors and completion address
bound at run entry. Only when a helper repeat exists, offset the tensor input
and shared panel descriptors, select the helper completion address and join
the four arriving helper warps (160 threads).
Keep the same destination and mass columns. Commit separately to the preparing
group's completion after its final consumer. That group can prepare its next
inputs independently. All eight warps drain their own last completion and meet
once on fold close before any shared state is captured or exported.

For readout, rank zero waits for all 128 threads and issues one or two ordered
MMAs from the two inputs before committing once. Advance the completion parity
once per actual batch. Do not reset it at a stripe or a window boundary.

## Storage and register grants

The budget is 640 threads at 96 registers and 224 KiB of addressable shared storage.
The first 16 KiB contains four independent 2,176-byte ID staging regions, four
delivery slots, traversal data and barriers. After the dependency wait one lane
of warp 3 copies the 48-byte route into this prefix. The entry rendezvous publishes it
before any worker binds a run or stripe. The next 80 KiB holds the read image,
12 KiB the routes and 4 KiB the narrow selectors and control. Reserve 128 bytes
of coordinate scratch per worker warp after the first 1,024 bytes of selectors.

Divide the remaining 112 KiB into independent four-warp group arenas. Project the span
onto each level in traversal order and charge at least 32 bytes per level per
row. For read use the largest power-of-two band from min(128,R) through 16
fitting 28 packed words beside 60 context and temporary registers and eight spare.
Within each preparing group the fold footprint is 128N bytes of panels plus 64
projected rows. Read requires 128 projected rows, at least 4 KiB for transpose,
and another 4 KiB after the landing if the team must preserve mass. Allocate the
larger footprint. Groups without fold work need only the read landing. Give each rank
a quarter of the current phase's landing. The fold completion retires the panels.
Before reusing the arena for fold, all four ranks finish the drain and any mass
restore, order their accesses and meet at named barrier 9 + t. This includes
empty phases on teams with fold work.

### Tensor maps and execution

The numerical contract uses one 2-D U8 map family per level on each side. Flatten batch,
plane and token to row, keeping the aligned level width as byte stride. Require 128-byte
tensor bases. Prepare X widths 16, 32, 64 and 128 through the level width. Each has a
one-row gather descriptor and a rectangle of 16 fold or 32 read rows. Use unit element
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
Readout moves X at band boundaries and selects its handles before the group loop. For every four active rows load one shared vector of signed coordinates
and issue all levels against it. Inspect the back edge for four R2UR transfers and
one gather per level. A wide address calculation in that loop pays once per request.
The width, offset, traversal and tail remain data. Only the level count controls
the number of issue sites.

Reserve 512 TMEM columns. Persistent FP32 values use columns 0–255, sparse metadata 256–263.
Reserve eight columns at 264+8t and 296+8t for group t's two read A inputs.
Fold always uses the first input of the preparing group. The
40-column read partial starts at 328+40t. Place the eight mass columns at
504−8t. Only group three overlaps itself, in columns 480 through 487. On slice
zero when that group owns live mass, store the original FP32 octet in two
four-word vectors per lane before combining partials for publication. After
readout, load the two vectors and write the same bits back into tensor memory.
This preserves both partials across windows without an extra rounding.

For fold, warp q supplies bank q. Bind each level once per run from its tile coordinates
and position in the fold order. Each warp uses a private quarter of its group's digit landing.
Select paired IDs from the rank snapshot, or synthesize consecutive IDs.
Start the value vectors and factor loads first. One elected thread arms the byte count and
issues the entire burst. Resolve the transfer width once per level and decode each set of
four token coordinates once for all the participating levels. Complete empty bank
generations with zero expected bytes. The warp issues its value and scale loads before
waiting for the previous tensor consumer to release A and B. This permits the next
round's global loads to overlap the current tensor operations. After staging values,
wait for the digit copies and expand into the coefficient panels. All stores, including
those for inactive banks, precede the ready arrival. Order shared writes to the async
proxy and finish tensor stores before that arrival. The issuer waits for all four ranks
and orders tensor consumption after their arrivals. A subsequent phase or deallocation
waits for the last hardware completion.

Physical K position k uses logical position 2×(k mod 8)+floor(k/8) for both values and digits.
Lanes k and k+16 expand that position together, dividing
the leaf coordinates at the planned split bit. Rotate the octet iteration by k modulo the
number of octets per lane. This spreads consecutive token rows across banks without changing
their coefficient destinations. Load two complete eight-channel vectors per
lane for tokens 2×floor(lane/4) and its successor, then transpose into the natural
TMEM quarter. Reuse the coefficient panels across value and narrow mass instructions.
Seed only the low partial. Combine the halves at capture by shuffle XOR 8 at N=16 and
N=32, or by adding columns four apart at N=64 and N=128.
Commit after the last consumer. Preserve FP32 state, publishing a separate rounded image.

For read, lane l of rank q in team s owns row 32×(q XOR s)+l through every K=16 step.
Stage all four private quarters, retaining projected digits in registers across the band.
Bind the two input columns, one completion address and one ready ID per stripe.
Ask for the previous completion before preparing the first operand. Wait only
at the conflicting store. Stream the second operand through the same registers
and finish both tensor stores together. For a leading width of 16, reuse the
widened vector with the next outside factor. Wider pairs share a factor.
The second descriptor advances 64 lines. No pair crosses a digit band or a
256-leaf image segment. A 16-leaf band uses only the first input and MMA.
A landing can
be reused once its last reader has taken the input. Issue M=128 N=40 K=16 against the image,
clearing accumulation on the first step. Capture before overwriting a partial. Scale each
live result once, reuse the retired raw landing for an eight-channel transpose and reduce
contiguous vectors into the joint planes. Only slice zero reduces the denominator.


## Worked instruction and lifetime checks

For a 16-leaf fold tile, batch 5 covers leaves 320 through 383. Producer 1 owns
the four lists 20 through 23. With counts 33, 0, 16 and 17, its single run takes
three rounds. The first uses both sparse pairs, the second uses both with one
bank each and the third uses only bank zero. Only the first pair is live in
round three. All four ranks participate in every operand generation. At 512
leaves per tile each preparing group uses four fragments of one list.
For a five-round run shared by two groups, the primary prepares rounds 0, 2
and 4. The helper prepares rounds 1 and 3. Both take the same record and
snapshot disjoint packet columns. Each starts at local repeat zero.
The final primary issue waits only for its own four warps.

Within a fold bank, lanes 12 through 15 take positions 6 and 7 together. They
read channel groups 0, 8, 16 and 24 and lanes 12 and 13 supply the scale and
coordinate for each row. Physical K positions 3 and 11 consume those same two
rows. A seven-token tail suppresses position 7. In the last slice of a 40-channel
call only the first channel vector is valid, but the scale for position 7 still
comes from lane 13 whenever the token exists.

Bind channel addresses and value and scale ordinals once per fold run. Ordinal 16
disables an owner independently of the packet count. For implicit packets form
the first adjacent ID pair of the subgroup once and add 16G to each halfword per turn. A live
explicit packet replaces the pair with the corresponding snapshot shuffle.
The repeat index is warp-uniform. Keep both 128-bit value loads and the scale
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

For a leading span H and split S,
a half-warp visits L = min(H, S)/8 octets per outside tuple. Its leaf starts at
half × S + tuple × H + 8 × ((j + k) mod L). Bind the source and panel addresses
of the first two visits once per run. The panel advances 64 bytes per leaf. Widen
those octets once and reuse them over the outside tuples. Stream any remaining
octets and use the same factor throughout each tuple. For L = 1 the second octet
has no load or store. Keeping every octet live through transfer issue would exceed
the register grant on wide projections.

Prime the first pair of value vectors and its scale. Keep two banks of eight
value registers, one scale and one signed coordinate each. The scale owner
computes the coordinate while forming its load address. Number iterations
locally within a preparation group, advancing by G packets per iteration.
At iteration i,

1. For i greater than zero, query the prior tensor completion before
   transposing the values for i−1 with eight MOVM. Check the reply and
   retry if needed at the first conflicting store. Publish
   two TMEM halves and wait for the private raw digit transfer.
2. Load the inputs for i−1. Write completed groups and retain just the last
   tuple's first one or two widened octets, factor and panel displacement.
   Fence all readers before reusing the landing.
3. If i is in range, issue its transfer. When i+1 exists, issue two LDG.128
   and the scale load for it. Check that these destinations remain distinct
   from the bank the next transpose consumes.
4. For i greater than zero, finish the retained stores, publish ready and
   commit the tensor consumers of i−1. The final iteration drains the last
   repeat without issuing a further transfer.

The fold arms a zero-byte transaction for an exhausted bank. All four ranks
advance the operand sequence together. The separately counted digit barrier
is private to a rank and persists across phase boundaries.

### State and publication

With physical row p within a quarter the channel is

    8 × ((p >> 1) AND 3) + 2 × (p >> 3) + (p AND 1).

At each state boundary permute fold coordinates into the storage order.
Use the [mirrored page geometry](../../specs/state/format.md#value-layout) for
every address. Load the three parts of a channel in batches of eight leaves.
After conversion the current TMEM store frees those input registers for the next
batch. At exit reduce the absolute maximum across each 32-channel group.
Quantize the current octet before prefetching the next while storing the current
mantissas and exponents. Only the low mass partial receives the entry value.
The other partial starts at zero. At N=16 and N=32 combine rows eight lanes apart.
At N=16 only lanes 0 through 7 own the combined result, at N=32 those with bit 3 clear.

At N=64 and N=128 separate the two eight-token updates by four columns. The
selector pages target column pairs (0,1), (2,3), (4,5) and (6,7). Visit pages
0 and 2 at N=64, then also 1 and 3 at N=128. Each step uses the same coefficient
panel as the corresponding value update. At capture, add the high four columns
of the loaded octet to the low four in registers. Publish columns 0 and 1 at
N=64 and columns 0 through 3 at N=128. Never write the combined result back to TMEM.

For publication, convert the source rank and fold index to physical level
coordinates. Split these into the destination rank and read index y. Each
worker lane binds two routes at entry. One pair of words names the value
row and ready barrier, and a third word names the mass octet. Use the
mapped cluster addresses for a distributed group.

Use the 64-byte MN-major swizzle. Let T = min(R,256), t = floor(y/T), and
k = y mod T. In units of 16-byte lines, with c the channel, the addresses
before swizzling are

    value = 4y + floor(c/8)
    mass  = 4096 + 4 × (floor(t/4) × T + k) + t mod 4

XOR the line with floor(y/2) mod 4. At each K=16 step the B descriptor
starts at the image base plus 4y lines with stride 32 and leading offset
4096 + t mod 4 − 4T × (t − floor(t/4)). This packs four consecutive
segments into each group of mass rows. Advance the segment for long stripes.

Each 16-column capture uses eight BF16 conversions, eight XOR-one shuffles,
eight byte permutations and eight routed word stores. Prefetch the next
tensor load after packing. XOR the channel pair offset into the stored
row address. Two aligned 64-byte runs carry a full warp's word stores
on the opposed-axis distribution. Gather the two narrow mass layouts
from the owning lanes before issuing full vector stores with seven zeros.
At fragment width 128 only the first two teams have mass data. Guard
small local boxes at the real leaf count.

Use a byte-counted arrival for the full image on distributed groups.
The receiving warp waits just before its first MMA, or at empty close,
and orders tensor consumption after publication. The first worker
aggregates local retirements and rearms the byte count before its
lanes send credits to the source CTAs. The final version needs no reuse
credit. Keep the cluster resident until all readers have finished.

### Read stripe

For 60 tokens in team 2, ranks 2 and 3 cover 32 and 28 tokens. Ranks 0 and 1
zero their quarters at first use and keep them zero for the stripe. Rank 0 still
issues every step. An empty quarter skips the raw transaction, coefficient
arithmetic and drain. It writes zeros once per visited A slot and still observes every
completion and contributes every ready arrival. Keep the same number of
steps by walking the whole band in steps of 16. A live read warp holds one
scale and row per lane. Within a band
retain up to four 16-byte leading vectors and up to eight outside bytes per other
level. Only one outside level can exceed four bytes. The same projected widths
and map selectors serve every band of the stripe. Advance X within each level
and account for the displacement within a 16-byte line. Transfer only live groups
of four explicit rows. Select the outside byte from a word pair with PRMT.
Keep the first 16 leading bytes widened across all outside tuples of a band.
Select later vectors by their step within each tuple. Bind the BF16 factor once per tuple, then publish
eight packed words per K=16 step. Wait on the image at the first step, or at close
on an empty stream.

The BF16 bit pattern formed by placing byte b in the low eight bits is
exactly b × 2⁻¹³³ for all 256 byte values. Scale the rounded read unit by
2¹³³ once on the host and multiply outside bytes in the usual order. Every
nonzero intermediate before this exponent shift is between 255⁻⁴ and 1/255,
up to FP32 rounding. After the shift the range is approximately 2¹⁰¹ to
2¹²⁵. Both FP32 and BF16 round identically under this change of exponent,
and zero stays zero. Eight packed multiplies per step recover the specified
coefficients. Fold uses the unshifted writer product and exact byte conversion
because the caller's writer scales have no such bound.

Load the 32 FP32 output channels together and the mass octet only on slice zero.
Transpose eight channels at a time through 1 KiB of the rank's retired landing.
Store vector h of row r at 2r + (h XOR bit 2 of r). In turn t, lane l reads
the vector for row 16t + floor(l/2) and half l mod 2. Keep both turns in registers
until all four channel groups are transposed. Guard each turn's live rows once
for up to four vector reductions. Guard mass separately. A complete stripe
therefore needs eight vector reduction sites per warp and one scalar site on
slice zero. The two elected TMA paths and these three row guards account for
five convergence regions in the combined worker. No reduction can use a
padded channel or row.
