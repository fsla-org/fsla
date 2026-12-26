# Blackwell carry layout and scheduling

The [planner](../../specs/kernels/carry_plan/blackwell.md) publishes two traversals per pair.
The compiled [carry](../../specs/kernels/carry/blackwell.md) arms supply the planner's occupancy
query only. The public operation, timing and inspection cannot run until numerical carry is built.
The programs below specify the implementation to build.

## Measurement boundaries

Use `carry_plan:time` for the planner. The carry package declares `carry:time_climb` for five
representative sparse and dense cells and `carry:time` for all 34 cells. Both measure one carry
launch over an already prepared plan and scale products. Allocate workspace and restore entry
state outside timing. Keep narrower diagnostics local and remove them before submission.

Inspection uses the same launch. The carry oracle checks the numerator, denominator and any requested
exit state from one call. State-only consumers request exit state and ignore both output planes.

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
Within each group a lane owns a prefix with log volume 4 through 11. Any longer
prefixes duplicate the final volume. A three-round butterfly finds each side's minimum independently.
A ballot on equality chooses the first lane, so an equal score retains the smaller tile. The full warp
then chooses the largest nonnegative benefit, with the first matching group breaking ties.
In `select_geometry`, each round doubles the box until it reaches the cluster volume. Score tile
prefixes only up to one pair's volume. Keep the winning visits as the next round's baseline.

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

The winning fold span and channel share determine physical N. The planner and the launch use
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

## Paired launch and tensor layout

Keep the descriptor axes of `CarryArm` in common/plan/prefill_arms.h. The generated launch chooses depth, share, window and stamp. Use the existing arm switch on host and generated uniform switches for CTA-uniform structural choices. Runtime values provide addresses and counts. The bound and launch use the same checked arithmetic. Preserve logical batch, head and term coordinates even when segmenting the call. Global products and offsets are wide, including total topology size 2³². Never shift a 32-bit one by 32. A call's true width stays in every global stride. Padded channel and digit work remains internal.

Let S be the share, V = min(product of aligned widths,32768/S), F and R the two planned logical tile volumes. Physical fold N = min(F,64 if S=64 else 128). Let passes=2 for S=64 and 1 otherwise, and b=2 for S=64 or N=128 and 4 otherwise. The orders, extents and region come from `select_geometry`. Reuse its density scores, tie order and probability estimates only to choose geometry. A bit permits work, zero certifies absence. Hardware cluster size is selected by the residency test in `cluster_bits`. Exchange fan-out is product of the per-axis maxima of the two boxes divided by V. Use the rank within that exchange region and preserve the CTA partner bit.

### Work units

1. Assign a physical fragment to each N consecutive leaves in fold order. Split the full 2,048-leaf narrow box into two 1,024-leaf halves. Within each half apply `CarryPair::first/count`, using triples and two doubles for a remainder of four. A singleton is legal. Each interval identifies a column group and up to three banks.
2. Intersect support over each logical tile. A packet is sixteen ordered u16 token IDs relative to the window.
   Use 0xffff at the end of a partial packet. An identity list of exactly 4,096 tokens advances by ordinal.
   A tile covering several fragments has one ID stream. Independent lists may have entirely different lengths.
3. Compile runs in physical interval order. For packet counts a,b,c in an independent interval, the fewest
   commands is M=max(a,b,c,ceil((a+b+c)/2)). Lay the three runs end to end. Pad to 2M,
   pair positions at distance M, and group equal pairs in twos wherever possible. Align
   an odd start with a residue. Assign ordinals in the resulting order within each bank.
4. A shared list traverses its intersected intervals in rounds. Each triple uses AB(P,P), AC(Q,P), BC(Q,Q)
   for successive packets P,Q. An odd P ends with AB(P,P), C(P). Each double takes the pair once per packet.
   For adjacent cuts aab / bcc, consume two center packets against one packet of each participating
   double. For aaa / abb / bb, use two a packets and one b. Letters denote list membership. Traverse
   each remaining suffix in order. List membership comes from geometry alone.
5. Lower the runs to physical actions once in the producer. Keep all references to a shared packet
   together. Each shared repetition occupies at most 16 commands and b=2. Hold an odd final
   repetition for pairing with the next odd one. Only complete even runs on disjoint lists may pass
   it. Preserve each bank's order and place a final unpaired repetition at the window tail.

### Published page

One physical instruction occupies a 2,432-byte slot. Assign explicit packets by first use in that
instruction. Control and IDs use independent credits at the same sequence number. Empty phases
publish a terminal header with zero actions. Zero unused control fields and never load unused IDs.

| Byte offset | Contents |
|---|---|
| 0, 8 | u64 sequence and u32 window |
| 12–15 | One byte each for phase (fold 0, read 1), body length L up to 32, explicit packet count up to 64 and final flag |
| 16 | u32 repeat count n, one for a literal body, read or empty phase |
| 20, 28, 36, 44 | u64 absolute fold group Q, absolute read stripe T, phase entry ordinal and untouched interval mask on the last fold instruction |
| 52–63 | Absolute raw fold ticket and number of tickets in the body |
| 64–191 | One u32 action per lane |
| 192–255 | One u16 per lane holding U and V strides in the low and high bytes |
| 256–319 | One u16 per action for raw ticket, source and value origin |
| 320–383 | Pairs of source selectors per raw fold ticket |
| 384–2431 | Up to 64 packets of 16 u16 IDs |

Use aligned word or vector loads for the header. A reference 0–63 names an explicit packet,
64–319 names an identity packet by subtracting 64, and 511 disables a side. Other values are invalid.

| Action | Inclusive bits |
|---|---|
| Fold | U 0–8, V 9–17, active bank mask 18–20, destination 21–26, first and last update 27 and 28 |
| Read | Starting reference 0–8, tile 9–15, term 16–19, valid rows minus one 20–26, last use of this partial in the window 27 |

Fold destination is 32×half+interval. AB and AC put A on U. BC puts B on U. Singles put A on U
or B or C on V. At repetition r advance each live reference by r times its stride within the same
mode. First applies only at r=0 and last only at r=n−1. For row j, k=rL+j, group=Q+floor(k/b)
and step=k mod b. For read row j, stripe=T+j. Token h selects packet ref+floor(h/16), element h mod 16.

Cut independent lists at complete groups within 32 positions. For shared lists also respect packet
ownership. A repeat must span whole groups, with unchanged destinations and masks. The least
common multiple of logical period and b gives a candidate body length. Check both capacities
and all reference increments. At S32 with F=V=1,024, the two triples and double take eight
commands repeated 128 times with identity references and no explicit IDs.

## Programs for one CTA

**Warps 0–3, supply.** Supply up to 32 different tile masks in a slab. Each warp handles 32 of the 128 words per list. Lane i supplies tile i. Zero-fill missing lists and rows beyond the last complete input word. The first present plane owns the entire quarter. Issue four asynchronous groups of eight words before waiting. Intersect subsequent planes through two alternating four-word strips. Retain the next strip in flight when consuming the previous one. Use the range OR for extent greater than one and original words at extent one. AND present levels in registers. Calls are padded to a multiple of 64 tokens. No omitted mask contributes a load. Raw layout is word-major across lists. For each 32-word quarter, keep the total and one eight-byte `WordIndex`. Its first word packs cumulative counts through words 8, 16 and 24 into ten bits apiece. Even a full third checkpoint is only 768. Its second word marks the nonempty input words after intersection. The quarter total supplies the last checkpoint. This index has the same size for every mask population. Publish the generation once all contributing copies and intersections are complete. A compacted position is always a rank within the intersection. There is no per-level list of ranks in HBM.

**Warps 0–3, schedule.** Batch independent packets across lists. A lane owns the extraction of
one packet, from its initial seek through its last ID store. A read stripe bounds the consumer's
work. It need not end the producer's warp batch. Count inactive lanes on short lists and tails.
Verify the full producer and its supporting roles before interpreting consumer timings.

Assign page j of the continuous sequence to warp j mod 4 and slot j mod depth. Keep sequence and generation continuous across phase changes. Snapshot quarter totals and run counts, use SHFL to assemble each run and warp max for its length. Select a quarter by its cumulative totals, then select an eight-word strip by the three packed checkpoints. Clear occupied positions before that strip. Seek by consuming only occupied words and dropping earlier bits in the boundary word. Keep the following occupied word in a register while extracting the next ID. Use `WordCursor` to pack the remaining nonempty quarters into registers in traversal order. Keep their row bases as bytes in one register. Shift the bases and masks together when the last occupied word in a quarter runs out. There is no per-token search through empty quarters. A residual with several set bits repeats the pending load.

Every in-range turn emits one ID. Use a single warp maximum of the requested counts for the trip bound, with two turns per iteration. An exhausted lane may prefetch from a wrapped row within the same initialized slab. The exclusive ID bound predicates stores through the final unrolled turn.

Acquire the previous free generation before writing each slot. Each participating writer orders its stores
before a converged ready arrival. The packed form supplies an explicit packet once even when reused by multiple fragments.

**Warps 4–27, traversal.** The issuer and operand workers snapshot the header, one action per lane and increments for
repeats, then return their control credits. Warp 11 needs only the end marker on fold. Broadcast the required action directly from its lane.
Release IDs after the last private lookup. Derive slot and parity from the absolute group ordinal,
including both words at depth three. Jump directly between owned positions. No role rebuilds the
packet pairing or carries a partially parsed instruction across a boundary. For a short final group,
signal the missing positions and issue only the live commands.

**Fold ownership.** Let H=b/2. Value team q mod 2 owns group q. Its three warps
4+4t+u own quarters u=0,1,2. Warp 7 and warp 11 retire packet credits without a lookup.
Warps 12–19 supply the coefficient commands. With at most eight leading words per lane per
command, worker (qH+h) mod 8 takes both commands of half h. Otherwise workers
2×((qH+h) mod 4)+step each take one. The limit is sixteen leading words in flight.

Use a common cursor measured in halves. For values set G=2H and use position tH
for team t. For coefficients set G to eight or four and use the half owner as the
position. At absolute group Q, position x starts at local half (x−QH) mod G and
advances by G. Its half within the group stays x mod H. A value worker takes all
H halves from that start. The physical slot starts at (Q+floor(firstHalf/H)) mod D
and advances by G/H groups modulo D. Include the empty half in a short group.
An idle worker still retires its page.

**Worker cursor.** Set skip=floor(firstHalf/H). Count commands remaining from the start
of the assigned group, including positions before this worker's half. Start at L×n−skip×b
and subtract 2G per assignment. A positive count requires a ready arrival even if the
half is empty. Only positions 2h+step below the count can own stores. Advance the prior
completion ordinal by G/H each time. Bind the ID address for writer j once per page.
Retire the ID credit after the last lookup when the next count is nonpositive.

**Completion generations.** Ready events follow physical slot q mod D and parity
floor(q/D) mod 2. Completion uses a separate address sequence of M=8 barriers. Even warp 7
commits q to free[q mod M]. Each worker and the odd prime acquire the prior occupant
p=q−D from free[p mod M] at parity floor(p/M) mod 2. Unsigned subtraction gives the
initial free parity of one for q below D. The low four bits suffice for completion.
Always use both words of Q for physical depth-three addressing.

M must cover D, and MH must be divisible by G. Thus the same worker waited for p−M
when that group existed. It cannot see an older phase. Warp 7 cannot commit p+M before
consuming q, which needs that worker's contribution. It cannot skip a phase. This proof
requires ordered visits within each team and holds across page and window boundaries.
For a read alias, find the last real group occupying the overlapping physical slot and
acquire that group's completion by ordinal. Keep the separate partial drain permissions.

**Warp 7, issuer.** Both ranks restore ones in the fourth quarter on first use after alias release.
The odd prime contributes to half zero. Even warp 7 waits for eleven arrivals on half zero and ten
on half one when b=4. Acquire capture permission before each first update. Issue live commands
in order, using the same B for both S64 passes. Only even pass zero updates mass. Commit free
to both partners after the last use. Close untouched intervals before advancing the window.
At launch exit the issuers in both CTAs observe the last D completion deliveries locally. For fewer than
D groups, negative ordinals test the initial free parity on unused addresses. Empty final
windows retain the previous end ordinal.

**Value program.** For S32 and S64, lane l takes command port floor(l/16) and
writer j=l mod 16 in each half. For S16 take one turn per command within a half.
The lane port selects the sub-bank within the quarter. The physical bank starts at row
(3×leafHalf+bank)×min(S,32). Select U for A or the B of BC, V for C or the other B.

Broadcast the descriptor from the command lane. Add repetition times increment.
Load an explicit ID or synthesize its ordinal. Retire the ID page at the last lookup.
For each live value port broadcast writers 8h+floor(l/4) for h=0,1 to four vector
lanes. Gather from the actual batch, token, head and channel stride. Each lane takes
min(S,32)/4 channels. Form the token row once with the true head count, using the high
bit for padding. The call bounds the total rows to INT_MAX. Scale the row by the true
byte width in wide arithmetic. Issue all 4H predicated vector loads before the first
transpose. Zero invalid channels and sentinel writers. After acquiring the slot,
transpose pairs with MOVM. Physical row r within a stripe selects channel
(floor(r/2) mod 4)×(stripe/4)+2 floor(r/8)+r mod 2. Store two rows eight apart per lane.
Iterate the two S64 passes with one set of vector registers.

**Coefficient program.** Lanes 0–15 own writers 0–15 of U and lanes 16–31 own
writers 0–15 of V. Resolve both sides independently of the value quarters.

1. At entry set L=max(1,N/32), T=min(L,leading box extent/16) and U=L/T. Select the register
   shape with a uniform switch over the possible T values. T leading vectors each serve U outside
   coordinates. For N=16 take the correct eight-byte half of the line. Every other vector is 16
   bytes and the next vector for this token is 16 bytes away.
2. For outside plane i precompute selector nibble j as
   ((16×T×j) >> shift[i]) & mask[i], for 0 ≤ j < U. Each local interval starts at a multiple
   of N/2 and the box origin is aligned to its extent. The bits changing inside the interval
   are disjoint from the starting coordinate. They occupy at most the two low bits of any
   outside byte index. OR the nibbles with 0x1111 times the starting index modulo four.
   All selected bytes belong to the same aligned word and stay in the same 16-byte row.
3. Encode the leading leaf, packet and stride for U and V in each command lane.
   Broadcast both descriptors per assigned step. Select by lane, apply the repeat stride,
   then gather a private ID. Issue all requests for the batch before consuming their data.
4. Stage the FP32 factor and T leading vectors. Load one byte per outside plane for U=1.
   Otherwise load one aligned word per plane and permute the selected bytes at retirement.
   Predicate global reads for a disabled side or missing writer. Build U products in original
   level order excluding the lead. Multiply by 64 and round each to a duplicated BF16 pair.
5. Widen each distinct octet once with four permutes and four packed multiplies by 2¹²⁷.
   Apply each of its U factors with four packed multiplies. Write line 32×octet+4 floor(jWriter/2)+2×side+jWriter mod 2 where
   octet=(j×T+a)×2+h for use j, vector a and octet half h. N=16 writes only octet zero.
   A missing writer in a live step writes zeros. A missing step suppresses every store.

**Publication.** Acquire prior paired completion before the first overwrite of each
slot. Order shared reads with the cluster acquire fence. Only A also requires the tensor
after-fence and any partial alias release. Finish the tensor stores and order both
halves with one warp join before signaling each half. For B fence the async proxy,
order the stores and join before signaling. Use lanes zero and one for a two-command
batch or lane zero per single command. Empty assignments still acquire and arrive.
A warp holds one assignment. Other warps prepare independent slots as warp 7 advances.

For example, at S32, N=32, rank one, AB followed by AC, the first value quarter takes A
in both commands. For AC its lane 19 supplies writer 3 to vector lanes 12–15 for
channels 32–63. In the coefficient warp, lane 3 handles writer 3 of U in both commands.
It expands leaves 16–31 relative to A and writes B lines 5 and 37 of each command.
Lane 19 handles writer 3 of V for B then C. A single A disables V and requires zeros.

**Warps 20–27, read digit supply.** Bind one panel per native level in traversal order. The sole possible
extra panel covers the second 128 bytes of a leading 256-byte extent. Dispatch that extra panel once,
before the window loop. Put the tensor maps first in the launch arguments and keep the selected map
addresses live. Bind by native level and physical width. The two rectangular coordinates are a column
including the rank times the native row stride, and the first row divided by two. A gathered row uses
the original stride. Only a full implicit stripe is rectangular.

For read depth D, warp 20+i owns slot i mod D and shard floor(i/D). Each stripe contributes R/band
tickets in order, even across window boundaries. Each shard takes every 8/D-th quartet, or its share
of rectangular panels. The leader of shard zero publishes the ticket after the prior readers return
the slot. Every shard contributes the exact number of bytes to full, including zero. After the final
ID capture return the page credit. The scratch for the elected issuer belongs only to its warp.
One lane forms four coordinates, with out-of-range positions set to an invalid row. The issuer loads
that tuple once and advances each panel destination independently.

For each additional panel the intended gather loop adds two uniform moves, a destination advance
and a gather. Depths two and four use 17 and 25 positions respectively for a quartet, including the tuple load,
four register transfers and loop control. Inspect both the normal and split paths inside the compiled
carry entry. A metadata load or another election inside the loop is a regression. Count binding,
page, tail, rectangle and credit work as well before comparing complete supply roles.

**Read teams.** With K=R/16, the planner funds two teams and a group of g=1, 2 or 4 K=16 steps.
Use warps (4,5,6,15) and (12,13,14,19). The first two workers of each team suffice for g=1.
Warp 11 publishes the tags. Group j of absolute stripe r has ordinal a=r×(K/g)+j, physical
slot and team a mod 2, generation floor(a/2). Jump by two. Warp 7 preserves K order.

Each worker h owns row bands h and h+4 of width W=32/g where present. Count active
bands m on this worker. For m positive, set localRow to
W×(h+4×(floor(lane/W) mod m))+lane mod W. For i from zero through m−1 the lane
expands step jg+floor(lane/(Wm))+i×(g/m). For example, two bands at g=4 give one
lane steps 0 and 2 and its partner steps 1 and 3. A worker without rows still returns
the raw credit and meets every required A completion and arrival.

Count the groups this team visits in the landing. Skip a team with zero visits.
For one visit execute the group directly, including the empty-worker handoffs.
For more visits advance by the team stride in a loop. Dispatch once across actions
only while the physical team, its signal addresses and visit count stay fixed.
On repeated visits make the paired completion and ready addresses warp uniform at
dispatch. Pass that team to each action. Keep the one-visit path free of these
reductions. A change in assignment or landing length requires a new check.

Bind the current raw ticket from the ring base on every action. Each 24-byte
ReadRawSlot has the armed generation at byte 0 and the full and empty barriers at
bytes 8 and 16. Derive slot and parity from the ticket and ring depth. Carry the
team's actual prior completion phase separately across slot reuse.

Bind each projected panel to the compacted local row once. A rectangle advances four
rows by four panel widths. A quartet advances by at least 128 bytes. The team first
acquires the landing's exact ticket, then the full barrier. Read only live rows. Keep
eight widened byte pairs when every private step uses one leading vector and its
period divides the team stride over multiple visits. Otherwise stream each distinct
vector. Use a predicated shared byte load per outside digit and convert directly
to FP32. Two private steps differ in leaf bit 5. If it belongs to an outside level,
load its second byte too. Reuse the ordered prefix before that level and apply
the remaining digits in order to both products.
Return the landing after the last private load and its proxy fence. Wait for the
preceding paired commit before overwriting A. Order the new stores before signaling
the issuer. Keep all inputs local to this action and landing. The tightest worker has
56 registers, with a 52-register target including the retained vector and loop state.

Use ordinal 2×localRow+c. Derive the outside coordinates at the start of each 16-leaf step. Reuse the scalar only while those coordinates stay fixed. In particular a 16-digit innermost extent changes the next outer coordinate at every step. Round 255⁻ᴰ to FP32 using nearest-even and apply ldexp with exponent 133. Never materialize 2¹³³. Multiply the outside bytes in the specified order. Pack the rounded BF16 factor and multiply raw byte pairs once. The packed raw byte equals byte×2⁻¹³³. Apply user read scales only at drain. Check each depth over every outside-digit tuple and every byte. The writer lacks the bound for that exponent shift.

Each eight-value half h writes line 128×stage + 64h + localRow. The two-plane K-major descriptor uses leading 64 and stride 8 in lines. Initialize every reserved stage, keep skipped rows in valid storage, and mask inactive D rows in both N halves. All assigned expansion warps release one contribution per group, even if empty. The even warp 7 waits for A and the image, issues g shared/shared M=128 × 2(S+8) × K=16 MMAs, initializes D at the first K=16, commits the group, and retires each A generation after its last use. A stripe's final group also releases its partial to the drain. At K=1 advance the producer by one stage, including across stripes. The A ring is separate from TMEM and from fold B.

**Warps 28–31.** Restore or zero state at entry. Capture the previous FP32 interval in bounded chunks before replacement, release the interval immediately after the last tensor read and its ordering edge, then publish the BF16 image. Map each leaf through its digits into read order. Send to the matching channel rank of its read pair and use local stores for self. When packing image rows in units of 16, let M=S+8. The line is floor(row/16)×(2M+8) + (floor(row/8) mod 2)×(M+1) + skew + 8×octet + row mod 8. Skew is zero for equal leading axes, otherwise the low three bits of the local fold-leading digit in the read view. Retain the same mapping for equal and different boxes.

On drain, quarter q reads token position 2×(32×(q mod 2)+lane)+c and output half floor(q/2). Use the true channel bound, apply the term product once, reduce four FP32 channels per vector and mass once from the first N half. For S=64 drain 72 columns in x32, x32 and x8 chunks with a bounded live set. Complete earlier reductions as necessary before the final load. Release the partial after its final captured register use, before the remaining global reductions. Never wait on a slot that needs this same credit. End a zero-work phase explicitly.

At exit use common/state_page.cuh and its physical 32-channel exponent groups. Share 16 combines both partners' maxima before either encodes. Exchange a bounded strip of maxima through retired schedule storage after its final credit. Even rank owns the shared exponent. Share 32 owns one group per rank, share 64 owns two. Only groups within the stored rounded width exist. Zero-pad stored tail lanes, skip nonexistent groups, and write mass and tail padding once. In-place updates wait for preceding entry reads. Preserve the shared stamp cursor and join both CTAs before releasing the 512-column allocation.

## Fold program measurement

For example, counts (5,4,2) need six commands. AB, AB, AB, AC, BC, A preserves
all three orders. With b=4 starting at group zero, value team zero takes commands
0–3 and team one takes 4–5. At N=32, warp 12 and warp 13 each take two commands from the
first group. Warp 14 takes 4–5. Warp 15 contributes twice for the empty half.

Count the page snapshot and retirement once per worker. Charge the value cursor once
per group and the coefficient cursor once per assigned batch. For two live 32-channel
ports per half, four vector loads, sixteen MOVM and eight half-quarter stores form the
value payload. Count predicated-off vector loads separately on partial turns. Check
the final load against the first scoreboard wait, including a wait on a NOP. Measure
address work, control, waits and barriers in the compiled stream.

At N=128 a leading extent of 16 supplies one vector to four uses. The first outside
coordinate can advance through four values, or two coordinates can each advance through
two. A leading extent of at least 64 instead supplies four vectors with one factor.
At dense S32 and F=1,024, 16 instructions describe 16,384 commands and 64 MiB of B stores.

Check both partners’ B words against an independent digit contraction and the transposed
A words against token-major input. Use the same feeder, real operand stores and group credits
for isolated timing. Report which dependent roles ran. Keep precompiled inputs in test fixtures outside the operator and its workspace.

## Storage, grants and progress

The geometry warp writes `CarryRoute` at byte 352 of the 384-byte private plan, after the
geometry writers synchronize. The stage offsets are bytes from the beginning of the CTA arena.
The range bases and the two published boxes retain their offsets. The arm uses the card's
opt-in CTA limit for the launch and the route calculation.

| Warps | Registers per thread | Role |
|---|---:|---|
| 0–3 | 96 | Mask supply and page generation |
| 4–19 | 64 | Values, expansion, tag writer and paired issuer |
| 20–27 | 48 | Digit transfer and coordinate preparation |
| 28–31 | 64 | Capture, image, partial drain and save |

The 1,024 threads start at 64 registers each. Two transfer groups donate 16 per lane. The
scheduler group acquires 32 per lane. Check for spills and local memory on every arm.

Reserve 56 KiB for the mask slabs, directories, input strips, four pages, barriers, per-warp
coordinate scratch and two tags. Then fund V × (2S + 24) bytes for the image, two B groups,
two A teams and two raw landings per side. Fit the largest read band first, then the largest
funded group up to four K=16 steps. Double whole fold and read rings in turn while capacity and
the required shard count permit. A read landing charges 64 rows per panel at a pitch of at
least 32 bytes per row. A 16-byte gather has space for padding between quartets.

| Storage | Publication | Earliest safe reuse |
|---|---|---|
| Mask strip | Completion of the asynchronous copies | Last consuming register load |
| Raw words and counts | All four completed quarters | Last enumeration access, including empty owners |
| Control | One owner after every writer lane orders stores | Private snapshot on warps 4–27 |
| Packets | One owner after every writer lane orders stores | Last private ID on every participating reader |
| Fold A and B | Ordered TMEM stores and proxy-visible B stores | Paired commit completion after both passes, plus all alias readers |
| FP32 state | Last committed update for that range | Both sets of four warps have captured the old value |
| Image | Every contributing sender finishes ordered local and remote stores | Last completed read MMA of all terms at each destination |
| Read A | All contributors including zero-work arrivals | Last read MMA completion in its group |
| Partial and tag | Final K completion and ordered tag release | Last private capture by every drain and metadata reader |

Use generation parity for each physical slot, including after zero work. Avoid changing an mbarrier arrival count on a live slot. Warps 4–27 each retire one control and one ID credit per page. Return unused credits immediately after acquisition. The prime acknowledgement and image visibility remain independent. Do not make a producer wait for a slot whose release requires the producer to publish a later page. Complete the current group or keep its bounded private operands and release input credits before waiting for the next page.

Track aliases by physical 8-column blocks. State is [0,384), selector storage [464,480). Fold A logical stage i maps to 384+8i+16[i≥10], with two stages per wide step. A read partial j uses [384+j(S+8),384+(j+1)(S+8)). Only overlapping ranges exchange ownership. On empty read windows still consume the image edge and terminate the tag stream. An empty fold keeps the previous state version. Order the final releases and joins before the even and odd partner deallocation.
