# Blackwell carry layout and scheduling

Use the [planner](../../specs/kernels/carry_plan/blackwell.md) to size a single CTA's three input streams. The
[carry](../../specs/kernels/carry/blackwell.md) owns state across all windows. Distinguish a logical tile, a supply
batch, a 16-token allocation unit, a warp's 16 × 16 expansion and a physical MMA. Only the ordered stream of
headers crosses these boundaries. No scheduler needs to reconstruct a token list.

## Measurement boundaries

All three entries allocate their workspace before timing. Use the same input draw and restore the
in-place state between samples. The names below are relative to `//csrc/fsla/src/`.

| Target | Measured work | Untimed preparation |
| --- | --- | --- |
| `carry_plan:time` | One planning launch | Allocate the plan and ranges |
| `carry:time` | One carry launch | Build the plan once and clear both outputs between samples |
| `carry:time_op` | Clear both outputs, then issue the planner and dependent carry on one stream | Allocate all three buffers |

The two kernels each have their own `:inspect`, `:check`, `:lint` and `:sanitize`. Inspect the same
isolated launch that the kernel timing entry measures. Its instruction counts apply to that launch alone.
Use the op entry to measure the overlap and cost of the combined call. A stamped op binds both launches
before either one runs. The carry oracle exercises the public call, including planning.

## Call workspace

The [segment policy](../../specs/interface/segments.md#memory-handle) and allocator use the same worst-case
layout in `common/plan/carry_plan.h`. The first 256 bytes hold the box, traversals, ring allocation and range
bases for up to eight readers and one writer at four levels. Each base counts digits from the end of the record.
Multiply it by the number of write batch-heads, ceil(T/32) and four to get a byte offset. Each reserved level
holds its full aligned width in digits, so its start is a multiple of 64 bytes even for one token.

For each write batch-head and its G readers, charge M masked digits, counting the union of read levels G times.
Reserve 4M × ceil(T/32) bytes after the record. Count the same number again for the projected masks. A tied mask
can use less. For total aligned width B, depth D and actual value width d, the remaining projected bytes are

    (G + 1) × (64 × ceil(T/64) × B + 4TD) + 2Td

Only the routing rows use whole 64-token tiles. The layer chooses whole windows for cuts. The allocator sizes
the actual last stretch, including its partial word. No per-CTA memory is charged to this global budget.

## Cooperative planner

A CTA has 128 threads. Compute the grid from the number of supplied mask words, capped by cooperative
residency for the compiled kernel and the actual card. At least one CTA participates even on a dense call
with no masks. Every CTA signals its dependent grid immediately. CTA zero assigns its first warp the decision.
The other warps can prepare independent work but must all reach the same cooperative publication barrier.

The deciding warp loads density bytes across heads and levels before the first probability update. Keep
one probability and visit count per owned head and level, two competing scores and the selected extent.
Doubling an extent consumes the previous probability. Schedule different levels or reader heads independently.
A candidate needs one multiply and one subtraction for q(2e) from q(e), a product over levels for visits and
a weighted sum across heads. Only the winning geometry and its traversals, range bases and ring bounds leave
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
then chooses the largest nonnegative benefit, with the first matching group breaking ties. Evaluate the
seed once and repeat at most six growth rounds. Keep the winning visits as the next round's baseline.

Transpose the density data once. The 32 lanes own the eight readers by four levels, with the first four
lanes also staging writer data. Issue the density loads before building the traversal keys. For each
head and level store q at each of the nine powers of two in a named shared tile. Use a nine-word row
stride. Concurrent row writes at one power visit distinct banks. When scoring, each instruction reads
one row, so equal addresses broadcast and different powers occupy distinct banks. The warp rendezvous
precedes any read of another lane's data. This costs at most 1,296 bytes a CTA.

Pack log extents as bytes. Each side needs one PRMT to visit levels in density order, one subtraction
and clamp per level to spend the prefix, and one PRMT to restore declared order. For each head issue D
independent shared loads per candidate, then D−1 multiplies. Cancel the common product of aligned widths
from all scores. Keep the reciprocal prefix volume exact by a power-of-two scale. Budget two packed
permutations per side, three packed shapes, the running scores and visits, and up to two sets of four
probabilities during head accumulation. Inspect the register peak of this warp against the residency
of the entire planner. A higher peak affects all 128 threads even though one warp selects.

Ring assignment in equal-depth order repeats one writer unit per active writer and 64 divided by the
maximum fold batch in reader units. Skip complete rounds using an integer affordability vote across
the warp. Try remaining writer units in stream order, then reader units, then any smaller writer units
that still fit. Cap each stream at its header capacity. Compare the result with single-unit assignment
for both writer counts, including partial rounds where the cheaper stream can advance alone.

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

## Placement in tensor memory

Use the SM100 single-CTA, non-weight-stationary BF16 form. In PTX ISA §9.7.18 the relevant layouts are D and F
(figures 217–218 and 221–222). Let S be the internal channel share and N = S + 8. Use one allocation of 512
columns, 128 lanes of four bytes each. The ranges are half open.

| Tenant | S = 64 | S = 32 | Last use |
| --- | --- | --- | --- |
| FP32 state | [0,288) | [0,320) | Exit reads |
| Two FP32 result banks | [288,360) | [320,360) | Completed extraction |
| Fold BF16 A | [360,424) | [360,424) | Consuming MMA completed |
| Reader BF16 A | [424,488) | [424,488) | Consuming MMA completed |
| Unassigned | [488,512) | [488,512) | None |

Pack the state in fold tile order with its batch digit varying fastest. State row i has slab floor(i/128), warp
rank floor(i/16) mod 4, half floor(i/64) mod 2 and row i mod 16. Its TMEM lane is 32 × rank + 16 × half + row.
Its first column is slab × N. This interleaves the two 64-row halves in a full 128-row slab. Permute A in exactly
the same order. Select the same half for both A and D at M = 64. A 16- or 32-leaf tile enables only the corresponding
D lanes in that half. Do not change accumulator shape or address inside a dependent chain.

Each read bank takes one half of the same N columns. An operand with K = 16 occupies eight columns of packed BF16 values
in its half. The two 64-column input rings each hold eight steps per half, or eight full 128-row steps for fold.
A stage holds two consecutive steps of K = 16. Fold has one sequence of four stages covering both
halves. Each read bank has its own sequence of four stages. The producer initializes its entire A range
once, then reserves a whole stage before overwriting live stripes. A stage never straddles a slab,
header or window. An empty stream takes one generation without storing any fragments.

A stripe belongs to one logical batch for the life of the header. Different stripes may have different
B descriptors. Only the D rows of the current command are enabled. For fold skip commands that have
exhausted their writer list. For readout each command initializes only its assigned rows on its first
K step and accumulates the remaining K steps. A mask protects D writes. All four ranks must finish
writing A before the first command uses it, and the stage remains reserved until the last command
completes. A single commit covers those uses. A bank is ready for extraction only after the last K
step of every command.

### One warp fragment

For warp lane t, the four words of a 16 × 256-bit TMEM store hold two pairs for row floor(t/4) and two for
that row plus eight. Each row's four BF16 elements start at K position 4 × (t mod 4). This is the register
order in PTX figure 189. For fold, transpose the 16 writer lines with a 16 × 16 byte matrix load. For readout,
load two 8 × 8 matrices of 16-bit elements, pairing adjacent routing bytes. Check the source addresses and
both registers with distinct byte labels before using either mapping. A convenient constant tile cannot expose
a row swap.

Preload the next routing and factor fragments independently. Convert the current bytes exactly, form packed
BF16 factors once per distinct token and combination of other digits, then scale both halves. Retain unscaled
words while another combination reuses them. For each complete warp fragment budget one matrix load, two
32-bit routing result registers, four BF16-pair multiplies and one four-register TMEM store. The conversion
and factor instructions are additional. Never expand on the supply path.

## Shared memory

Use the arm's opt-in capacity. Place the fixed allocations first, then the runtime ring region. Start the value
arrays and the constant ones tile on their swizzle period. Each unit spans two periods. Arrange all value arrays
together, then routing planes, scales and indices, so a change in one unit's scale width cannot misalign the
next value array. Derive the fit from the same layout function used for addressing.

### Image

One run holds 16 leaves in read tile order, with the read batch digit varying fastest. Use units of 16 bytes.
For row k in a run, channel octet j and run number r, the line is

    r × (2N + 8) + skew + floor(k / 8) × (N + 1) + 8j + (k mod 8)

The last octet holds mass. The unswizzled MN-major B descriptor has a stride offset of eight lines
between channel octets and a leading offset of N+1 lines to the second group of eight rows. Set skew to zero if both batch levels coincide.
Otherwise the fold batch digit is constant within each read run. Use its low three bits for skew so that
each group of eight rows published by a fold warp visits eight distinct 16-byte bank groups. The last line
is at most 2N + 7 within the run. A per-leaf table of 16-bit line offsets maps fold order to the first octet.
The full image occupies 76 KiB at S = 64 and 88 KiB at S = 32.

For each block of 16 rows and eight columns, pipeline the next TMEM load before packing the current result.
Budget one 512-byte collective load, two pair conversions per thread and one 256-byte matrix store per block.
There are 288 such blocks at full share 64 and 320 at full share 32. Only the first mass column is live.
Keep entry and exit conversions separate from this loop. Use the state page accessor, never load a neighbor's
tail concurrently with a write to it, and assign disjoint exponent bytes to different channel slices.

### Gathered values

For a share S, a value row contains L = S/8 lines of 16 bytes each. The warp copies 32 lines
per strip, covering R = 32/L rows. One unit holds 16 rows and needs C = 16/R strips. Store the
global row number for position t at word (t mod R) × C + floor(t/R) of the unit's token plane.
Fill unused positions with all bits set. Every live row number fits in 31 bits.

Each group of L lanes loads its C consecutive indices in one vector. For lane l and strip i, read
eight channels at slice × S + 8 × (l mod L) from the indexed row using the caller's full channel
stride. The valid row limit is 2³¹ for a live channel octet and zero otherwise. A failed unsigned
comparison zero-fills the full 16-byte destination line, including channel tails and missing rows.

For logical line x = l + 32i, write line x XOR (floor(x/8) mod L). This is the MN-major B swizzle
with 16-byte atomicity, 128 bytes wide for S = 64 and 64 bytes wide for S = 32. Each warp strip
covers four disjoint groups of eight lines. The stride to the second eight rows is S lines.
The relative leading displacement reaches the common tile of ones after the value arrays.

Check both swizzle periods, every partial unit and the first unit after ring wrap. Decode
destinations with the descriptor's row and octet formula independently of the copy order.

### Ring sizing

The following budget uses 16 headers per stream, 64 bytes per header including its generation barriers, 1 KiB
for CTA-wide controls, and two bytes per state leaf for publication offsets. The header budget is 3 KiB.
Use 32-bit list entries for the reader head and window-relative index, with the same width for writer indices.
Reserve a separate region per stream for each payload kind. A unit always contains 16 positions.

For tile extents e, let L be the sum of ceil(e/16) across levels. This counts every aligned 16-byte digit
line touched by one token. At depths through four, a maximum extent of 256 and volume at most 1,024 give
L ≤ 19. The scale stride a is 4, 8, 16 or 16 bytes at depths one through four respectively. Unit sizes in bytes:

    fold     16 × (2S + 16L_fold + a + 4)
    read     16 × (16L_read + 4)

Count the 16 × S ones tile once outside the rings. At a 227 KiB opt-in budget the residual payload capacity
is 144 KiB at S = 64 and 132 KiB at S = 32. The following arithmetic assumes both fold streams active.
The maximum fold batch is selected before assigning extra units.

| Share, depth, fold/read lines | Fold / read unit bytes | Max writers | Units in fold 0 / fold 1 / read | Residual bytes |
| --- | --- | ---: | --- | ---: |
| 64, 2, 2 / 3 | 2752 / 832 | 64 | 23 / 23 / 25 | 64 |
| 64, 4, 19 / 19 | 7232 / 4928 | 32 | 6 / 6 / 12 | 1536 |
| 32, 4, 19 / 19 | 6208 / 4928 | 32 | 6 / 6 / 12 | 1536 |

These numbers are allocation estimates. Charge all alignment, barriers, tags and scratch in the actual layout
before using its residual space. Verify two full batches fit each active stream. No maximum list population
enters the proof. The consumer loops over batches for any longer list.

## Ownership and progress

A supplier owns the next unit, free count and oldest and next header sequences. Use sequence-derived barrier
phases independently of the payload cursor. Before staging a batch, reclaim the oldest release until
both a header and enough units for its entire prefix are free. Round each list separately to 16 rows.
Read the total unit count before overwriting a header. A batch can wrap,
but no unit wraps. An empty window advances its control generation and all associated release obligations.
No completion may require a future reservation by the producer it unblocks.

| Storage | Issuer and publication | Last use and permission to refill |
| --- | --- | --- |
| Fold input | Supply signals routing and value readiness independently | Final MMA consuming B, after routing and header reads |
| Reader input | Supply signals listed IDs and routing | All expansion and last output-address reads complete |
| A fragments | All store lanes complete stores, fence and signal ready | Issuer commits last consumer to its release barrier |
| State | Fold updates finish before publication | Publishers finish old reads before another update |
| Image | Publishers order shared stores before signaling the MMA consumer | Completion of last read MMA |
| Output bank | Issuer initializes on first K, commits final K | Drainers finish TMEM loads before reuse |

For a store-to-MMA handoff use the TMEM store wait and before-thread-sync fence on the writing threads,
synchronize, then use the after-thread-sync fence on the issuing side. For an MMA-to-load handoff commit to
the barrier, wait for the matching phase, fence after synchronization and wait for the resulting TMEM loads
before using their registers. Order shared-memory producers and asynchronous readers across proxies as required.
One thread's commit includes its earlier tracked operations in that CTA group. Separate barrier addresses
do not isolate the streams' histories. Place the commit at the last use and continue issuing other ready bursts.

At a boundary, publication takes priority over speculative fold expansion. Finish a partially accumulated bank
without requiring another free bank. A blocked value gather cannot prevent a ready reader burst. Readout can
drain across publication after releasing the image. Before teardown retire every outstanding generation,
including the final batch of each stream. Use the same protocol for an empty stream and a partial last window.

## Register and issue budgets

At 512 threads the 65,536-register file permits 128 registers per thread on average. Start with an equal ceiling
for each aligned group. Measure the maximum simultaneous live set per phase, including compiler temporaries.
If redistributing, all four warps of a group execute the same register change. Keep independent fragments in
flight across the load-to-use distance. A wait at the point of issue defeats that overlap.

| Group | Values live together | Initial instruction and register accounting |
| --- | --- | --- |
| Supply and issuer | List prefix, value row indices, slot cursors or the two stream descriptors and phases | One vector of indices and four or two 16-byte copies per lane per unit. Budget each routing plane separately. One MMA per physical step and one completion commit per release point. |
| Fold | Two fragments or a publication stripe | Two loaded byte words and four expanded words per fragment, plus factors. Publishing two stripes holds eight FP32 words and up to four packed words per thread. Budget state encoding as a separate peak. |
| Reader | Two fragments, reusable byte vectors and factors | Four pair multiplies per thread per active 16 × 16 fragment. Each 64 × 16 operand takes one MMA even when fewer than four fragments are live. |
| Drain | Output addresses and two extraction stripes | Four FP32 words per thread per 16 × 8 stripe. The full 64-channel group contributes 32 pair adds per live reader and one scalar mass add on slice zero. |

Check the generated code by region. Compare actual register and instruction counts with these component counts,
including address formation, conversion, barriers, predicates and inactive lanes. Measure time waiting on inputs,
free A, free D and the previous image separately. A full input ring with no free D diagnoses a different
dependency from an empty input ring with an idle issuer.

### Window handoffs and instruction targets

The issuer warp owns the tensor allocation. All its lanes allocate and relinquish the permit before the
entry rendezvous. One lane selects bursts. All its lanes deallocate after the exit rendezvous. Budget one
allocation, one permit release, one deallocation and two CTA rendezvous per block. Issue the dependent launch
signal at entry. Initialize all header and control barriers before waiting for the planner.
Use the CTA index to identify the channel slice, state box and write head. The number of boxes
and slices comes from the launch envelope, independent of their per-level extents.

Use monotonically advancing sequences for headers, A stages and output banks. For capacity C the index is
sequence modulo C and the wait parity is bit log2(C) of the sequence. The consumer waits for this generation
on the ready barrier. On reuse the producer waits for the previous generation on the release barrier. The
first turn has no previous user. Keep each sequence in one register. Never derive a bank generation from a
window number. The number of batches can vary between windows.

A supplier signals the header once after a warp rendezvous. Each lane signals routing on copy
completion and, for a writer, signals values separately after its value copies. An empty header
uses ordinary arrivals with the same counts. The issuer releases a writer header. Each extraction
warp contributes one release for a reader header.
Each participating expansion warp posts one arrival for the entire burst, including ranks without live rows.
For M = 64, a live rank stores one or two fragments, waits for the stores together and fences once. For M = 128
the same wait covers both halves. Disabled fold destinations and reader stripes outside the listed count
need no A store. Every active stripe still consumes zero-filled K tails. The issuer checks the pending streams at a burst
boundary, skips a busy output bank and retains the other stream's progress. Target one readiness check
per pending A stage, one values check per fold header and one bank check per reader header on reuse.
Budget three stage cursors, two header cursors for fold, the reader header cursor, one output cursor,
one stream preference and the pending bits. The last consumer releases the A stage. Release a writer
header with the last value access and a reader header after extraction. A drain warp signals once per
bank, four arrivals before reuse. Publication has four arrivals and one release per window. The release
covers the last fold and last image use and is independent of the output reductions.

### Addressing and state handoff

Use the least significant block bit for the slice when a head spans two slices. The following bits
select the box in fold order, then the write batch-head. For each level split its digit into the low
bits selected inside the box and the high bits from the box number. The plan grows each execution
tile by a prefix of that side's traversal, so the low bits of a row in traversal order are the leaf
within the tile. Permute the local digits from fold order to read order for the image. Insert the
full digits in the persistent plane in stored order. The flat leaf within one head fits 32 unsigned
bits. Widen before adding the head or multiplying by page bytes.

Map a publisher warp to its 32 TMEM lanes. In a 128-row slab, lane t of warp rank r owns fold row
16r + (t mod 16) + 64 floor(t/16). Eight consecutive lanes therefore write eight distinct image
bank groups. Precompute each live fold row's first image line once in the publication table. The
publication loop needs one table entry per lane and slab, reused for all channel octets. Each octet
across a warp takes one 32-row TMEM load, four packed conversions per lane and one 16-byte shared
store per lane. The 32-row transfer combines the two 16-row blocks above. Keep two octets live. Start
the next load before packing the previous octet. A tail slab has zeroed inactive TMEM rows, and only
the live lanes publish. Fence all the stores to the async proxy before signaling the issuer.

At the call boundaries each 32-channel group uses four independent 16-byte hi and 8-byte lo accesses
per leaf and one exponent byte. Issue all four pairs before decoding or packing. Budget 24 packed
words, up to 32 FP32 values and the row addresses per lane. The exponent reduction is local to that
lane. The mass is one FP32 word per leaf on slice zero. Access only the owned tail fields even for
in-place updates. A null plane skips the corresponding boundary uniformly across the CTA. Keep the
window loop independent of those decisions.

### Sparse supply

Distribute runs of consecutive tiles to alternating writers. Each run covers one 64-row fold
destination or one larger tile. Limit the run to the number of tiles per active writer in small
boxes. The read supplier walks every tile in order. A ticket identifies a window, a tile and a head.
Preserve a partial reader list across heads of the same tile. Each batch keeps its own tile and rounds
up to a whole number of 16-token units. Mark the last frame of each stream in each window. Only an empty
stream issues a zero-count header. It participates in the same generation protocol and occupies no units.

Each lane reads one token word per present level. Select the input mask at extent one or the planner's
reduced mask at a larger extent, striding by width divided by extent. Select the plane bases once at
entry. Reader lane h holds the bases for head h and broadcasts them for that head's tickets.
AND the held words while issuing the next ticket. The call contains whole 64-token rows.
Mask off excess words in the final window.
Bind each level's 64-row byte stride at launch. At entry distribute the at most 64 packed tile
origins across lanes, two per lane. Broadcast one origin per ticket and hold it for staging.

The control tile gives each supplier 64 consecutive 32-bit indices. In each round ballot the
nonempty words. A contributing lane takes its lowest bit and stores the token ID at the current
count plus the popcount of voting lanes below it. Keep the bit for the next round if its rank
falls outside the batch. Each store covers at most 32 consecutive ranks, hence distinct banks
and one wavefront. Read back in strips of 32 consecutive words, also one wavefront per strip.
Synchronize the warp before reading and before reusing the indices. Within a head the order
is by round then lane. A full ballot may span two batches.

### Shared handoffs

A frame consists of the logical batches published by one header. Admit a writer batch if it starts
strictly after the previous batch in the same 64-row destination and the combined payload fits half
the stream. Repeated tiles and tiles at least 64 rows wide get independent frames. For readout admit
the next whole batch if its padded rows fit in the remaining stripes of the bank. Close the frame at
the first non-fitting batch or the end of the window. Every first batch fits by the two-batch ring
guarantee. A producer reclaiming space waits only on older published frames. It never needs a release
from its own open frame. The four fold ranks and the issuer alternate streams in the same order,
dropping a stream after its end record until the next window.

The first 32 bytes of a header are barriers. The next four words hold the window, total payload units,
origin and commands. Origin stores the circular starting unit in the low byte. Its high byte holds the
longest member's unit count in bits 24–30 and the end-of-window flag in bit 31. Each command byte holds
the tile's 16-leaf line in six high bits and the unit count minus one in two low bits.
Cumulative unit count terminates the command stream, so byte zero is a valid command.
The last four words describe the ranks. The low ten bits give the tile row, the
next six the starting unit and the third byte the live count. Copy the high byte of the origin to
every rank, including inactive ones. Each rank loads only its own word. A final frame with payload
completes every K step and slab before the issuer advances to the next window.
An unused stripe has zero count. The reader token plane holds window-relative indices and reader
numbers. The writer token plane holds global value row numbers until the supply warp loads them.

For the issuer, budget one readiness decision per pair, one command per distinct B operand and
one release after the final command. Each live rank holds two routing fragments and their factors.
The supply warp holds one stripe word per lane and the packed command word. The issuer retains
the command words and K positions across scheduler visits. Only the bank header and its stripe
map survive to extraction.

Pack one disable byte per physical stripe, then replicate each byte into its own mask register.
Fold selects the stripe from the tile row and fills all four stripes for spans of 64 or more.
Readout selects consecutive stripes from its running offset and the command's unit count.

Precompute a value descriptor per writer stream. After wrapping the unit index, add
`unit × 2S × (1 − 65536)` modulo 2³² to its low word. Advancing one unit moves the start
forward by 2S lines and shortens the distance to the ones tile by the same amount. Both fields
stay within shared memory. For paired reads the first row is a multiple of 32, so adding 16 sets
one bit without a carry. Advance the image descriptor by `2N + 8 + skew(16)` lines for that pair.

### Staging a listed batch

Use one unit per 16 list positions. Each writer token contributes D scale words. Stage the scales
in planes of 16 entries each and copy the routing digits. Synchronize the supplier warp after storing
the row indices. At publication post routing completion before issuing the value copies so expansion
can begin while values are in flight. Copy all reserved writer units in order from the frame's ring
cursor, wrapping between units. Each copy completion arrival covers the lane's preceding asynchronous
copies, so a later frame can also depend on older outstanding transfers.

For every supplied routing line, lane t copies the aligned 16-byte digit run for token t. Store the
lines plane-major within a unit. Each axis contributes one run through extent 16,
then one per 16 digits. Count the aligned runs of each axis independently. A partial final unit explicitly clears its
unused coefficients. Each lane contributes a completion to the routing barrier after its final
asynchronous copy. Synchronize token stores before the leader publishes the header. Keep the header
and payload reserved until the last consumer of this generation.

### Output extraction

Each drain warp takes 16 rows of one bank. Its lanes own two pairs of channels per octet, on reader
rows t/4 and t/4+8 of the stripe. Load the value stripe and mass stripe before waiting on either.
Retain the compacted token IDs and the output addresses in registers. Release both the bank and the
reader header before issuing the reductions. For a full slice, issue one straight run of pair reductions
per reader. A partial slice stops at its last live octet. Only the first lane of each group of four adds
mass on slice zero. Inactive readers contribute no memory requests. One convergence point after the
last contribution rejoins the partial rows and mass owners before the next bank.
