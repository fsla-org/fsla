# Blackwell carry layout and scheduling

Use the [planner](../../specs/kernels/carry_plan/blackwell.md) to size a CTA's writer streams. The
[carry](../../specs/kernels/carry/blackwell.md) owns state across all windows. Distinguish a logical tile, a supply
batch, a 16-token allocation unit, a warp's 16 × 16 expansion and a physical MMA. Writer pairs publish ordered headers. Each reader builds and consumes its own list.

## Measurement boundaries

All three entries allocate their workspace before timing. Use the same input draw and restore the
in-place state between samples. The names below are relative to `//csrc/fsla/src/`.

| Target | Measured work | Untimed preparation |
| --- | --- | --- |
| `carry_plan:time` | One planning launch | Allocate the plan and ranges |
| `carry:time` | One carry launch | Prepare factors and the plan once and clear outputs between samples |
| `carry:time_op` | Refresh factors, clear both outputs, then issue the planner and dependent carry on one stream | Allocate the plan, factor buffers and outputs |

The two kernels each have their own `:inspect`, `:check`, `:lint` and `:sanitize`. Inspect the same
isolated launch that the kernel timing entry measures. Its instruction counts apply to that launch alone.
Use the op entry to measure the overlap and cost of the combined call. A stamped op binds both launches
before either one runs. The carry oracle exercises the public call, including planning.

## Call workspace

The [segment policy](../../specs/interface/segments.md#memory-handle) and allocator use the same worst-case
layout in `common/plan/carry_plan.h`. The first 256 bytes hold the box, traversals, ring allocation and range
bases for up to eight terms and one writer at four levels. Each base counts digits from the end of the record.
Multiply it by the number of write batch-heads, ceil(T/32) and four to get a byte offset. Each reserved level
holds its full aligned width in digits, so its start is a multiple of 64 bytes even for one token.

For each write batch-head and its G terms, charge M masked digits, counting the union of read levels G times.
Reserve 4M × ceil(T/32) bytes after the record. Count the same number again for the projected masks. A tied mask
can use less. For total aligned width B, depth D and actual value width d, the remaining projected bytes are

    (G + 1) × (64 × ceil(T/64) × B + 4TD) + 2Td

Also charge 4T bytes per writer for the prepared writer product and 4TG for the read products
when D exceeds one. A one-level read aliases its contiguous scale. The factor arrays and digit
planes are head-major. The two zeroed sums are also head-major with consecutive token rows.

Only the routing rows use whole 64-token tiles. The layer chooses whole windows for cuts. The allocator sizes
the actual last stretch, including its partial word. No per-CTA memory is charged to this global budget.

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
then chooses the largest nonnegative benefit, with the first matching group breaking ties. Evaluate the
seed once and repeat at most six growth rounds. Keep the winning visits as the next round's baseline.

Transpose the density data once. The 32 lanes own the eight terms by four levels, with the first four
lanes also staging writer data. Issue the density loads before building the traversal keys. For each
density entry store q at each of the nine powers of two in a named shared tile. Use a nine-word row
stride. Concurrent row writes at one power visit distinct banks. When scoring, each instruction reads
one row, so equal addresses broadcast and different powers occupy distinct banks. The warp rendezvous
precedes any read of another lane's data. This costs at most 1,296 bytes a CTA.

Pack log extents as bytes. Each side needs one PRMT to visit levels in density order, one subtraction
and clamp per level to spend the prefix, and one PRMT to restore declared order. For the write and each term issue D
independent shared loads per candidate, then D−1 multiplies. Cancel the common product of aligned widths
from all scores. Keep the reciprocal prefix volume exact by a power-of-two scale. Budget two packed
permutations per side, three packed shapes, the running scores and visits, and up to two sets of four
probabilities while summing term costs. Inspect the register peak of this warp against the residency
of the entire planner. A higher peak affects all 128 threads even though one warp selects.

Size each writer stream in two generations. Compare the capacity remaining after fixed tenants
with the cost of two, four and eight strips per generation for all active writers together.
The number of satisfied comparisons is the log2 strip count. No division or per-window choice is needed.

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
| Fold BF16 A | [288,352) | [320,384) | Consuming MMA completed |
| Unassigned | [352,512) | [384,512) | None |

Pack the state in fold tile order with its batch digit varying fastest. State row i has slab floor(i/128), warp
rank floor(i/16) mod 4, half floor(i/64) mod 2 and row i mod 16. Its TMEM lane is 32 × rank + 16 × half + row.
Its first column is slab × N. This interleaves the two 64-row halves in a full 128-row slab. Permute A in exactly
the same order. Select the same half for both A and D at M = 64. A 16- or 32-leaf tile enables only the corresponding
D lanes in that half. Do not change accumulator shape or address inside a dependent chain.

Fold has four shared A stages. Each holds two consecutive K16 steps of eight columns each, covering
both halves. Initialize the whole ring once. A stage stays within one slab and header. Every producer
advances its turn and signals readiness, even on an empty stripe. The issuer skips a step if the
writer list has run out. Stripes in a stage can have different B descriptors. Each command enables
only the destination rows of its own tile. All four producers complete their stores before the first
command. One commit releases the stage after its last command.


## Register and issue budgets

Each warpgroup makes a uniform register request. All 512 threads meet before the requests and at
exit. Do not put a CTA barrier inside a role. The two groups returning registers run independently of
the groups acquiring them. The four groups use 128 × (160 + 80 + 112 + 160) = 65,536 registers.

| Physical warps | Registers per thread | Live across the inner loop |
| --- | ---: | --- |
| 0–3 and 13–15 | 160 | One mask ahead, two strips of token and coefficient data, up to 36 FP32 outputs, image fragments |
| 4–7 | 80 | Two mask words per level for the next group, residual words, list sizes and value addresses |
| 8–11 | 112 | Two fold packets, coordinate table, phase and header cursors. Publication reuses the registers for up to five octets |
| 12 | 160 | Two value descriptor bases, four row masks, four stripe tags, A and header phases. Shares a grant with three readers |

The upper bound for one reader's two K16 panels is four matrix words, four scalar bytes per
non-matrix level in separate registers, two token indices and two factors per strip, plus control.
Compare the emitted live ranges with the grant at each depth. A wide stripe adds a prefetched
continuation panel and uses the same weight and contraction operations.

## Shared memory

The image and the remaining value payload form the dynamic reservation. Separate named objects hold
128 control bytes, four aligned 48-byte headers, one two-byte publication offset per leaf, 2,048 bytes
of writer indices, 896 bytes of private reader indices and eight fold packets of 32 × (16 + 4D) bytes.
Round the start of the payload up to the full eight-row swizzle period, 512 bytes at S = 32
or 1,024 at S = 64. The shared tiles begin on 16-byte boundaries. Charge the planner the largest
possible gap, 496 or 1,008 bytes, before sizing either stream. The tensor descriptor uses base
offset zero. Each gathered strip or mass tile takes 16 × 2S bytes, exactly two periods.
The two streams are adjacent. The mass tile follows the active value strips. Only column zero holds ones.
A missing value channel or a writer beyond the end of a list copies zeros.

### Image

Convert from box fold order to read order by projecting each digit. For each 16-row run, map
logical K = 4j + i to physical K = 2j + (i mod 2) + 8 floor(i/2). A reader lane can then use
four adjacent digit bytes directly with the two K pairs in its MMA fragment. No register exchange
is needed. In units of 16-byte lines, for physical row k within run r, half h = floor(k/8),
channel octet j and N = S + 8, the location is

    r (2N + 8) + skew + h (N + 1) + ((k + 3h) mod 8) + 8j

The skew is zero for matching primary axes. Otherwise it is the low three bits of the fold
coordinate, constant over the read run. Apply the upper-half rotation on both stores and loads.
Every group of eight publishing lanes uses eight bank groups. The image takes 76 KiB at S = 64
and 88 KiB at S = 32. Derive the target once at state entry. Publish 32 rows per warp using
five parallel TMEM loads, then four more for S = 64. Each octet needs four packed conversions
and one 16-byte store. Only live rows publish.

## Ownership and progress

### Window handoffs and instruction targets

A fresh call initializes the persistent TMEM rows to zero. Only a bound entry reads the stored pages.
The fold warps publish after the previous issuer commit and all seven image releases. The issuer
waits for all four publishers before the first mutation. Readers can gather ahead, then wait before
the first image access. Each reader releases once after the last image use, including an empty window.
The release barrier counts all eight arrivals, seven readers plus the issuer commit. Each A
stage counts just one release from the issuer. Suspended waits vote on the barrier result so
the entire warp retries or continues together. The same image release protects the last fold before exit. Only a bound exit writes pages. Slice zero
owns mass. The other slices still receive the same rounded coefficients.

### Sparse supply

Each writer pair visits its own destination runs in order. Within a run, assign list j to member
j mod 2. A lane represents 32 adjacent tokens. Form the intersection of the plan's digit or range
words across levels, treating an absent mask as all ones and out-of-window lanes as zero.
Reverse each residual word once. A ballot, two population counts, a highest-bit search and a
predicated shared store enumerate a round. Only lanes that stored an ID remove their bit.
Fetch the next destination's mask before draining the current one.

The pair waits for its two-generation slot, writes linear window-local IDs and uses one named
barrier reduction to agree on remaining tokens. Every member writes its own rank tags and arrives on
the header. Bits 0–3 select the local strip, bit 4 the stream, bits 6–9 the 64-aligned destination,
bits 16–21 the count and bits 30 and 31 continuation and end. Empty ranks publish zero counts.
Both warps issue 16-byte asynchronous copies for their lists and arrive on the value barrier.
A header can cover four 16-leaf lists, two 32-leaf lists or one larger list, subject to the reserved
capacity. With less space, shrink lists from 32 to 16 tokens and then split the destination.

### Fold and issue

The four producers and issuer follow the same two cursors. Stay on the stream until the whole
destination is complete. Alternate only while both streams are active. Preserve phases across windows.
A producer reads one rank tag and one ID per lane. Use the 64-row coordinate to broadcast a digit
offset from the lane table. Gather one 16-byte line, one aligned four-byte word per other level
and the writer factor. Commit a group before waiting to depth one on the other bank. Commit an
empty group at the tail. Synchronize the warp before consuming other lanes' copies.

Load the transposed byte matrix and the scalar factors. Pair each rounded BF16 factor with its
neighbor and scale by 64 after rounding. Permuting bytes into BF16 bit patterns gives byte × 2^-133.
Multiplication by 2^127 gives byte / 64 exactly. The final packed product rounds once. The scaled
factor fits whenever the largest coefficient does, since a nonzero row reaches byte 255.
Store one or two K16 stripes in TMEM. For M128, two consecutive packets populate one stage,
so acquire on the first and signal on the second. For M64 each packet owns a separate stage.
Even empty ranks advance the phase.

The issuer warp elects one lane for the whole call. At entry, lanes 0–15 each form one word of
the four row masks and broadcast them to the warp. The issuer uses the producers' stream order
and header phases. Its independent A counter needs only the stage index and generation parity,
so unsigned wrap preserves both. Each tile's first rank supplies the count, with the other ranks'
counts masked to zero. After the A and B barriers the elected lane issues the first K16 step
for a nonempty list and the second for more than 16 tokens. Commit completion separately for
the A stage, the final use of the header and the final state update of the window.

### Register readout

Assign (term, tile) jobs cyclically. Permute tile visits by XOR with a box-dependent tile offset,
using the same coordinate for the masks and the image. If there are fewer jobs than readers,
divide each job's mask words into disjoint ranges. Two warp quotients give the reader's range
number and the number of ranges in that job. Assign logical reader zero to physical
warp three so that the first extra job lands away from the issuer's partition. Swap the two
job ranks after assigning private storage. In a partial window, excess lanes alias the final
in-bounds mask word and clear their result before compaction. A reader owns 32 indices and keeps the next
16-token strip in flight while consuming the previous one. The read unit scaled by 2^133 absorbs
the byte permutation's exponent. The remaining digit products stay normal for nonzero prefixes
at every supported depth.

For the first K16 panel, add the displacement within a 64-token routing tile to the digit base.
Use a widening multiply for the tile index times the level pitch. On a tile of at least 32 leaves,
the second K16 changes only row bit four. If the innermost level owns that bit, load the next
matrix block 1,024 bytes ahead and reuse the rounded factors. Otherwise load the adjacent byte
of the one scalar level that owns the bit, reuse the matrix bytes and recompute the factors
in level order. Select the reused operands at contraction so the fetch can overlap the prior
strip. On longer tiles fetch the next K16 before consuming the current one. Never contract
across unrelated lists.

Keep the image address for each lane across windows. Add the strip's line and skew once, then
advance to the adjacent panel by the pitch and the skew change for row bit four.
For flattened write head h, start the mass at h × T and the numerator at h × T × d_v.
The token index is local to the head. Only the input value gather strides over heads.
Multiply each row's adjacent FP32 pairs by the common term product with independent rounding. Issue paired FP32 adds to
the joint numerator and scalar adds to the joint mass on slice zero. The scalar and paired adds preserve FP32 subnormals. The unused mass columns are
zero, so their lanes add zero. Absent rows have zero scale and valid addresses. Omit the upper
eight rows together when possible. Stop at the last live octet of a partial channel slice.
