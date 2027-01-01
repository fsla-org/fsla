# Blackwell producer layout and scheduling

The stage graph of the [Blackwell producer](../../specs/kernels/producer/blackwell.md): what each role does in its steady
state, what it waits on, what is in flight ahead of use and the registers that holds. The spec names the units used here: a
token block, a row, a column tile, a group and a stage. A stage is the steady-state window of the supply and the issuer, a
tile that of the solver warps.

## Work and storage

The [resource protocol](../pipelining.md#sharing-a-resource) separates a unit of work
from a reusable address. Changing the copy depth leaves the equations, tile ownership
and output locations unchanged.

- In prefill, a run assigns token pairs to one head. The projection tile ordinal advances
  across pair boundaries. Each hidden slice consumes one visit of the runtime copy ring.
  The bias alternates between two stages once per tile. Each block owns one tensor
  accumulator, reused on every tile. These counters advance at different rates.
- In decode, the unit owns its rows and output. The supply warp and projectors advance
  the copy ring once per copy across passes, counting the initial fill exactly once.
  The sum slot depends only on the unit ordinal. The projectors publish sums with a
  named barrier, and solvers return the slot after register capture. The named barriers
  park the waiting cohort and include inactive sequences in the handoff.

A detached credit pairs readiness with permission to reuse a copy or accumulator.
The copy engine signals readiness after the expected bytes arrive. The issuer returns
a prefill copy or bias stage through tensor completion after the last asynchronous read.
Each prefill solver warp returns its share of the accumulator after its tensor loads
and fence, before solving held rows. Bias stores cross the async proxy before publication.
Decode projectors also fence the proxy after reading a copy and synchronize their warp
before releasing it. A projector with no assigned octets still owes an arrival and has
no shared reads to fence. These hardware events remain at the point of last use.

### Across kernel calls

Training gives each writer block and token range its own forward operands. The
[training contract](../../specs/kernels/prefill-backward.md) governs their lifetime.
The layer holds immutable operands and joint sums for every retained pullback.
A tied mask can share backing storage. Gradients for the individual uses remain
distinct until the producer combines them.

The first scan retains its destinations per range. The complementary scan completes
each range in its own traversal order. Carry uses both joint gradients, then intra
uses the denominator gradient and the readout reciprocal with the original padded
cotangent. Release the numerator gradient after the final carry use, and the other
seeds after intra. The producer then consumes the completed gradients and adds to
the layer's FP32 destinations. Reuse within this sequence follows caller-stream order,
including under graph replay. CTA barriers cannot establish that order across kernels.
Early launch of a dependent grid does not end an operand's lifetime.

## Hidden input slices

The prefill map uses the slice pointer and dimensions `[hidden, input_tokens, batch]`, fastest
first. Its byte strides are twice the hidden width and the distance between sequence starts.
Only the pitch sees the original prompt length. The supply warp addresses token and batch
separately, so a box crossing the local token bound reads zeros even in the middle of a prompt.

Decode addresses the sequence on the third axis of its four-dimensional map. The second stride
is the input batch pitch and the last is the batch size times that pitch. Weight maps retain their
packed strides. For a single sequence both producers supply the packed pitch to the encoder.

## Launch decisions

The launch function (`csrc/fsla/src/common/plan/produce_layout.h`, `ProduceLayout::cut`) decides these from the call's
hidden width, its logical widths, its gains and its value width, and the launch hands them to the kernel as arguments.

| Decision | Rule |
| --- | --- |
| A head's columns | Its routing weights' columns in their order, the levels at their logical widths, then its value columns |
| A tile | A run of whole rows in that order, at most 256 columns; the head's gain columns lead its first tile and its value columns close one tile. A tile's runs each start on a column that is a multiple of 8: the gains pad to 8 and the values start on the next 8. A tile's last 16-word load stays inside 256 columns |
| The cut | The fewest tiles; of the cuts with that count, the fewest rows past the held rows; of those, the one whose widest tile is narrowest |
| A step's N | The tile's columns rounded up to 8; the columns past the tile's are summed and never read |
| Blocks a step | Two; one where the call's pairs, a CTA each, would fill at most half the card's SMs |
| Live blocks | The blocks of a step, or one for a sequence's odd last block |
| A slot | 16,384 bytes per allocated block and 128 bytes a column of the head's widest tile |
| Ring depth | The most slots that fit the stages tile, up to the eight the barriers are declared for, and at least two |
| Held rows | Each of a tile's rows in order where the thread's eleven 16-word chunks still take it, a row the chunks its width rounds up to. The gain columns and the value columns are never held as rows |
| Head groups | As many heads as their weights fit half the card's L2, and at least one |
| Runs | A sequence's pairs of token blocks split evenly, as many runs a write head as put a CTA on each of the card's SMs, at least one and at most a run a pair |

## Publishing writer densities

A run belongs to one writer. Each solver warp adds its structural support count to the
writer's row using the same predicate as the mask ballot. The counter array is contiguous
int64 `[B, H_w, rows + 1]`. The final slot holds the completion count. The launch clears the
array once on its stream before the kernel. Tied read rows need no additional counter.

After the CTA rendezvous, lane zero of warp zero performs one acquire-release increment on
its writer's completion slot. The warp synchronizes and broadcasts the previous count. Only
the last of that writer's runs reads its counters. Four adjacent lanes cover a side's four
possible levels. A warp covers eight sides per pass, with at most three passes for the write
and sixteen terms. Each lane writes one byte per active pass to its writer's matrix. No CTA
waits for another writer, and no extra kernel or host read is needed.

## Tensor memory

A lane is a token of a block. Columns are 32-bit.

| Tenant | First column | Columns | A lane's words |
| --- | ---: | ---: | --- |
| The first block's accumulator | 0 | 256 | Column c is the token's FP32 sum for the tile's column c |
| The second block's accumulator | 256 | 256 | The same, for the second block's token |

## Shared memory

| Tile | Holds | Written |
| --- | --- | --- |
| Controls | Every barrier below and the tensor memory base | At entry |
| Ones | 128 lines of 16 bytes, three BF16 ones and five zeros: the first eight elements of the bias step's A operand | At entry |
| Bias lines, two | 256 lines of 16 bytes, a column's centered FP32 bias as three BF16 pieces and five zeros: the first eight elements of the bias step's B operand | By warp 9, a tile ahead |
| Zeros | 256 lines of 16 bytes: the last eight elements of both operands of the bias step | At entry |
| Stages | The ring's slots: one hidden-state box of 128 or 256 token lines of 128 bytes, then the weight slice, a line of 128 bytes a column | By the supply lane's copies |

The launch sizes the hidden-state box for the number of blocks in a step. The second block begins
16,384 bytes after the first, a whole number of swizzle periods, so one copy puts both blocks in
the layout the issuer reads. The map ends at the true sequence length. In an odd final pair, the
second block is zero-filled and has no tensor steps. The ready barrier counts the full box even then.

The stages tile is the one run-time tile. In a slot's K-major layout under the 128-byte swizzle,
a line holds 64 elements of one token or one weight column. Each run starts on a multiple of eight lines
to respect the swizzle period. The launch uses six fixed tensor maps per weight tensor for boxes of
8 << k lines. It lists up to ten weight copies per tile, in increasing box size within each run.

At every stage the supply lane walks the list backwards to issue each run's largest box first.
The boxes write disjoint lines and all count toward the same ready barrier. The solvers ignore
columns a box reads past its run. The bias step uses plain K-major 16-byte lines. Both operands
share a block of zeros for the last eight elements of the step.

## The stage graph

Each row is a level of work. Nothing waits on work its own role just issued.

| Work | Role | Waits on | In flight ahead of use | Its completion hands off |
| --- | --- | --- | --- | --- |
| A slot's tile copies | Supply lane | The slot's release | Every slot the issuer does not hold | The slot full, on the copies' bytes |
| A tile's bias lines: eight 4-byte global loads per lane, row centering, BF16 splits and eight 16-byte shared stores | Warp 9, every lane | The lines' release | A tile ahead of the bias step | The lines ready |
| A block's bias step | Issuer | The bias lines ready and the last hidden step issued | None | The block's hand-over. The lines are released after both blocks |
| A stage's steps, block by block | Issuer | The slot full and, for the first stage, the block's accumulator released | The supply is ahead | The stage's commit releases the slot |
| The hand-over: the rows left in place and the values swept, then a block's held rows loaded | The block's four solver warps | The accumulator's hand-over | A sweep's next chunk; then all eleven loads of a thread's chunks, and one wait | The accumulator's release |
| A row left in place: its loads, its solve, its stores | The same warps | Its own loads | The next chunk's load | Nothing of its own |
| The held rows: solve, quantize, stores | Solver warps | The accumulator's hand-over | A chunk's logits on two to four chains; nothing on memory | Nothing |
| The density's reductions | One lane a solver warp | A row's solve | One a row that can make zeros | Nothing |

### The issuer's order

The issuer waits for a tile's bias lines, then walks its stages. Each stage contributes four
steps per live block. At the first stage the issuer waits for each block's previous accumulator
release before writing that block. Its first hidden step overwrites the accumulator. All later
steps add to it.

In the last stage the issuer adds each block's bias step after the full dot product. A large
common bias added earlier can round away small contributions from each stage before they sum.
The issuer commits the block's hand-over immediately after its bias step so the first block's
solvers can start while the second block finishes. It commits the bias lines' release only after
both blocks, including when the first and last stages coincide. Each stage ends with a commit
releasing its operand slot.

### A solver warp's order

Warp w holds lane quarter w mod 4 of block w div 4: a thread is a token. For each tile the warp solves the rows it
holds, which are the tile before's, one after another as soon as it holds them, and then waits for its accumulator's
hand-over. At a head's first hand-over the gain columns
come first: each thread forms its token's gains and holds them for the head. It then sweeps the rows left in place and the
values where they are, a chunk in flight ahead, issues the eleven loads of its chunks as one burst, waits once, masks the
tail of a held row that ends inside a chunk, and fences its tensor reads. The warp synchronizes
after the fences and before lane zero signals the accumulator's release. An absent block still
synchronizes and signals, without reading the accumulator. The held words of the tile before
are dead through the sweeps, so the sweeps' chunks and the held words never share the registers. The CTA's last group has
no tile after it and is solved after its last step.

The solver can skip two scans at hand-over. If the tile holds every row in registers, the warp
has no rows to solve in tensor memory. The launch also marks a tile when any held row has a partial
final chunk. Only those tiles need the scan that masks the unused logits.

A thread holds eleven chunks of sixteen words each. The launch assigns whole chunks to held rows
in solve order. The first held row starts at slot zero. When that row finishes, slot zero is free.
Each subsequent held row moves its first chunk there once. All passes use that chunk directly,
including every sweep of a sixteen-wide row. The remaining chunks stay in their original slots,
reached by ordered comparisons. Moving the first chunk cannot overwrite a future row because
the held rows occupy disjoint ranges in increasing order.

One row program reads either those registers or tensor memory. A held sparse row subtracts its
maximum in place once, before the sweeps. A row in tensor memory subtracts the maximum on each
load. The maximum and threshold used inside a compiled segment are opaque to the compiler so
that it cannot keep every chunk's differences live across the loop.

All solves work relative to the row maximum. Each sparse sweep starts from the previous sweep's threshold,
beginning at −1. A logit's contribution is the positive part of `(logit - maximum) - threshold`. The distance
from the maximum to the threshold is then simply `-threshold`, even when the absolute threshold would round to
the maximum. Within a sweep a chunk's sixteen logits run on two to four chains.

### The supply warp's order

Warp 9 waits for the tile's bias lines to be released. Each lane loads eight bias words.
For each logical row in the tile, lanes select their columns of that row and reduce the maximum
across the warp. Each lane subtracts it only from that row's columns before the BF16 split.
An eight-column group can cross a row boundary. Padding, gains and values take no part.
The warp stores the lines, fences and signals readiness. A run has a single write head,
so the bias rows repeat for every token pair. With one or two tiles, each buffer retains the same
tile after its first use. Without routing bias both buffers retain zeros for any tile count. The
warp skips rebuilding those lines but still waits for release, fences and signals readiness on
every visit. Its elected lane then waits for the
slot's release, states the bytes the slot's barrier expects and issues the slot's copies. The order runs on across a
tile's end and across a pair's: every role counts its run's tiles pair after pair, so a hand-off never restarts.

## Hand-offs

Every barrier is a transaction barrier in the controls tile. A waiter counts its own uses of a barrier to know the phase it
waits for. Every party walks every barrier of its role for every tile and stage, an absent block's among them, so no
waiter is ever a lap behind its barrier.

| Barrier | Completes on | Waited on by |
| --- | --- | --- |
| A slot full, a ring's depth of them | The lane's arrival and its copies' bytes | The issuer, before the slot's first step |
| A slot released | The stage's commit | The supply lane |
| Bias lines ready, two | Warp 9's arrival after its lanes' fences | The issuer, before the tile's first stage |
| Bias lines released | The commit after the last stage's bias steps | Warp 9 |
| An accumulator handed over, two | The commit after the block's last step of a tile | The block's four solver warps |
| An accumulator released | Four arrivals, one per solver warp after its warp barrier | The issuer, before the next tile's first hidden step for that block |

The issuer commits one operand slot release per stage. The last stage also commits the two
accumulator hand-overs and the bias lines' release, even when the second block is absent.

The order of every wait and arrival is replayed outside the kernel under random interleavings, each tenant's contents
tagged, before a role's body changes it.

## Registers

The [spec](../../specs/kernels/producer/blackwell.md#registers) fixes each warpgroup's count.

| Role | Phase | Live registers a thread |
| --- | --- | --- |
| Solver | The hand-over | Two or three chunks of a sweep, then the held words loading, up to 176; the token's seventeen gains |
| Solver | A row | The held words; for each row in flight its max, its threshold and its sums; the gains |
| Solver | A row left in place | Two chunks of 16 words, a third where the row ends inside a chunk; the row's max, threshold and sums; the gains |
| Issuer | Every phase | The step's two descriptors and its accumulator's address; its facts of the call packed |
| Supply | Every phase | A copy's source and destination; a lane's eight bias words while it writes the lines |

## Components

The final sweep visits increasing 16-digit chunks in both register and tensor-memory rows.
`Row::store` keeps the preceding four packed words per lane.
Width 16 writes immediately. At larger widths an odd chunk writes the pair at the even chunk's
offset. `store_zeros` continues the same sequence, so a partial even chunk is emitted with its
zero neighbor. Only the digit stores are paired. Each chunk keeps its ballots and live count.
The last store happens before the accumulator release for an in-place row.

The final sparse sweep compares the centered logits with the final threshold. Each group
of four digits carries four support predicates alongside the four rounded values. The ballot
and live count share the predicates with the input tail excluded. This leaves the ballot
independent of the normalized excess, its square and both byte conversions.

In the saved variant, the host assigns one extra column to each level-zero solve that
lacks an ungained use. Its solver stores the FP32 maximum once per token before applying
any gain. This adds four bytes per selected solve and physical token. Tied reads still
get separate weighted scales. No additional projection, launch or synchronization is needed.

Each component's line is stated here before its code: who executes it, how often, and what a trip issues.

| Component | Executes | A trip |
| --- | --- | --- |
| Supply, a slot | One elected lane of warp 9, once a stage | One wait for the slot's release, one arrival stating the slot's bytes, one copy for all hidden-state rows in the slot and one per weight box |
| Supply, the bias lines | Warp 9's lanes, once a tile | One wait, a fence and one arrival. Rebuilding the lines takes eight loads per lane when biased, a maximum per biased row, the splits and eight 16-byte stores per lane |
| Issuer, a stage | One elected lane of warp 8, once a stage | One slot wait, four hidden steps per live block and a slot commit. The first stage waits for each reused accumulator. The last adds a bias step per live block, commits both hand-overs and releases the bias lines |
| Solver, the hand-over | Each solver warp, once a tile | One wait, eleven loads of 16 words, one wait, a tensor fence, a warp barrier and one arrival |
| Solver, a softmax row of w logits | Each solver warp, a row it holds | w / 2 for the max; a logit a multiply-add, an exponential, an add and a round; three a packed word of four digits; a reciprocal; one digit store per 32 aligned columns rounded up and one scale store |
| Solver, an entmax 1.5 row of w logits | The same | w / 2 for the max. Center each held logit once. Each sweep takes its part above the threshold, accumulates the sum, sum of squares and count, and votes on whether any count moved. A square root and reciprocal give the next threshold. Quantization squares the normalized excess. Four digits share a packed word. Each digit has a ballot and a live count. There is one digit store per 32 aligned columns rounded up, four mask stores per 16 columns and a scale store. |
| Solver, a sparsemax row of w logits | The same | The same centering, sum, count, vote, reciprocal, packing and stores. The threshold uses the sum alone and the normalized excess gives the digit directly. |
| Solver, the values | Each solver warp, once a head | A load of 16 words, eight conversions to BF16 pairs and two 16-byte stores, a 16 channels |
| Solver, the density | One lane a solver warp, a row that can make zeros | One integer reduction |

## The decode form

What the [decode form](../../specs/kernels/producer/blackwell.md#the-decode-form) rests on, as
`csrc/fsla/src/produce_decode/blackwell/produce_decode_arm.cuh` builds it.

### The launch's decisions

`produce_decode.cu` turns the head into UNITS, a row each (a first level's with the head's gain columns as further octets) and
the values two octets at a time, and cuts them into tiles (`decode_tiles`: a CTA an SM, at most a tile a unit). A unit's
PASSES are twelve octets each. A pass's weight columns are listed as boxes of 8, 16, 32 or 64 columns, its logits' run
and then its gains'.

### Dividing shared memory

`DecodeStorage::divide` uses two different widths. Each sum slot holds the widest **unit** including gains,
even when assembling that unit takes several passes. A copy needs only the widest **pass**, up to twelve
octets. The ring starts on a swizzle period (1,024 bytes). The two slots occupy the high end of
the tile so a stage address depends only on the ring index and the copy size. Between the ring and the
slots each ring position has room for two plain FP32 boxes, the routing biases then the gain biases.
An absent operand costs zero bytes. Each box starts on a 128-byte boundary. Its payload rounds to an
octet plus four floats to cover the leading offset. The two boxes together reserve at most 640 bytes
per position. The barrier counts only transferred bytes, excluding the gaps between boxes. At three octets the
pair takes 3,168 bytes. At the maximum of 35 octets it takes 36,960 bytes.

1. Reserve two sum slots and space for two copies. A compile-time check covers both at the largest widths.
2. When the hidden width is a multiple of 64, start with four stages per copy. If the row needs more than
   four stages and two twelve-stage copies fit, grow to twelve. Then admit a third copy if it fits.
   Both lengths keep the bank turn described below.
3. The plain view takes one stage per copy. Give it as many copies as fit up to the eight barrier pairs.

The order follows full producer timings on B200 with the same input and a flushed L2. At hidden width 8,192
and four 16-wide levels, moving from two to three twelve-stage copies reduced the median from 14.53 to
12.93 µs. Two twenty-stage copies took 13.82 µs. For 256 × 256 the third four-stage copy reduced 25.82 to
21.57 µs. Four copies fit only after reducing the length to three stages, which took 23.78 µs. For
32 × 64 × 32, three, four and five four-stage copies took 10.24, 10.30 and 10.40 µs. These measurements
compare the choices available to the allocator. Several shapes already used the selected depth.

### The copies

A tile copy costs the warp that issues it about 50 cycles whatever its bytes, and one warp's copies issue in turn
(warpline's B200 card, the hand-off `cp.async.bulk.128`). So a pass is few large copies, and a copy of 16 bytes a lane
is the slowest way to fill a stage.

The maps are four-dimension views of the caller's tensors (`encode_map_4d`). The WIDE view cuts the hidden width into
stages, a stage's stride 128 bytes, so one box brings several stages of each of its lines and lands them as 128-byte
lines under the 128-byte swizzle, a row's stages on consecutive lines. The WIDE view splits each row into whole stages
and so requires a hidden width divisible by 64. The PLAIN view uses a single stage per box for every other width. The launch passes just the selected
view. The four routing maps and four value maps occupy one array indexed by the copy's map field.

THE PROJECTOR'S LOAD AND THE BANKS ([bank conflicts](../bank-conflicts.md#the-bank-model)). A load is 16 bytes a lane,
so it is served eight lanes at a time, and eight lanes are two rows' four pieces. A row's piece `c` of a line lies at
piece `c XOR (line mod 8)`, and a row's line of a stage is the copy's stage count past the row before it. Where that
count is 4 past a multiple of 8 the two rows' lines differ by 4 modulo 8, so their pieces lie in different halves of a
line: eight places, one wavefront, four a load, which is the least 512 bytes take. An odd count leaves the two rows on
the same four places three stages in four: seven wavefronts a load. The plain view's one stage a copy is that case.

A copy's rows are the group's sixteen sequences' hidden states, then the pass's columns.

THE BIASES. Supply includes the bias boxes in the first copy's byte count and issues them on that same
barrier. The ring position's release covers all reads of the boxes. A pass with routing bias takes one
box at its first routing column, as wide as the widest routing row up to a pass. A pass containing gains
takes one box from the head's first gain. If two passes share the gains each fetches that box and uses
its own octets. Only the first copy of each pass does this work, including when the register grant splits
the supply loop.

Each bias map views the head slice as a flat array of floats. Its origin is rounded down to a 16-byte
boundary. A copy starts at the 16-byte boundary containing the first
requested float. The projector skips up to three leading floats, including any from the preceding head
of a sliced weight tensor. A box may extend into the next row or head. Only the requested columns
contribute to a solve and the map fills zeros past the slice. The boxes have no swizzle. The four lanes
of a group read consecutive pairs, one word at a time because the first column can be odd. Other
groups read the same words. The raw binding includes the leading floats of both maps
when it checks read ranges against writable operands. No trailing padding is added to a read
range because the map zero-fills past the logical end.

THE ENTRY. The supply warp initializes the copy barriers and arrives at the named entry barrier. The other
warps wait there. While the solver warps lower their register counts, supply issues the first pass's copies up
to the ring capacity. Then warps 0–3 raise their register counts at one shared instruction. A longer first pass
resumes at the next copy. Supply cannot wait for a slot release before the grant because the projectors need
that grant to consume the slot. All named hand-offs use the PTX barrier forms that allow roles to arrive and
wait at different instructions.

### The register tensor step

A lane is `(g, t)`, `g` its index over 4 and `t` its index modulo 4. It holds the hidden states of sequences `g` and
`g + 8` and the weights of the octet's column `g`, at K pairs `2t` and `2t + 8`, and the sums of those two sequences at
columns `2t` and `2t + 1`. K is summed over, so its order is free: a lane's 16-byte load of a line's chunk `t` feeds two
steps, its first two words and then its last two, and its load of chunk `4 + t` two more, for both operands alike. A
stage is four steps an octet. `ops::register_mma` takes a sequence's low and high K words together and orders them for
the instruction itself.

### The projector's order

Warp `w` of the three takes a pass's octets `w`, `w + 3` and so on, four at most. It waits on the copy's transaction
barrier. On the first copy each lane reads the bias pair for columns `2t` and `2t + 1` of each of
its biased octets. It holds the pairs across the pass. The warp loads stage zero of every copy.
With at least three stages left, it loads the odd stage before stepping the even one,
then loads the next even stage before stepping the odd one. The next trip starts with that even stage in registers.
With two stages left the warp loads the odd one, steps the even one and keeps the odd operands for the last stage.
With one left it already holds the last stage's operands. Both paths finish with the same four steps per octet.
Each warp thus loads each stage's operands once, including for a copy of just one stage.

Each warp with work reads the group's hidden states for every stage. A group of eight sequences or fewer loads only
the first eight rows. An octet's four steps a stage go to as many chains as give the warp four (`chains`), its share
of the twelve that fill the tensor pipe. After the last stage every reading lane fences
its shared reads against the next asynchronous copy. The warp synchronizes before lane zero releases the slot.
A warp with no octets participates in the wait and release without reading the slot. At the end of
a pass each lane sums its chains, adds the same centered routing bias or original gain bias to both
sequences, and stores two sums per sequence in the slot. Values skip the bias addition.

For a biased routing unit each projector warp loads the row's FP32 biases once before its
first pass. Consecutive lanes read consecutive columns in groups of 32, with out-of-row
loads disabled. The warp reduces the maximum over the whole row, including later passes.
One register holds this common offset across passes. The octet index selects whether to
subtract it from the staged pair. Gain octets keep their original biases even in a mixed pass.

### A slot

A unit's slot is a block an octet, each 16 sequences of 8 sums. A block's stride is 528 bytes: the 16 past its 512 turn
each next block's banks by four words, so a solver's lanes, an octet each, load 16 bytes without a conflict.

### A solver warp's order

It is parked on the slot's named barrier until the unit's sums land (a polled barrier's sixteen warps took most of
the SM's issues and its load port from the projectors), takes its sequence's octets, one a lane (a first-level row's
gain octets into a second set of eight registers), and releases the slot before it solves. A warp whose sequence the
call does not have releases the slot and takes nothing. The solver has no bias loads. A row's totals (its
largest, its sums, its count) cross the lanes by halving distances from the unit's reach, which covers its lanes of
logits and the lanes that hold the head's gains; a logit past the width is absent from every total and its digit is
zero. Each lane subtracts the maximum once and keeps the centered logits through the sweeps.
A lane stores eight digits into the token's line. The lane that holds a gain's column stores that plane's scale
with its gain, and the first lane the scale of a plane with no gain. For each output the warp stores one
8-byte word per active lane at the plane index times the aligned octet count plus the lane index.
Each pair of lanes fills one 16-byte block. Consecutive blocks have no intervening token lines. What the
warp branches on is voted across it.

### Registers

A projector thread holds two stages of operands, a stage four 16-byte chunks of hidden states and two an octet, and at
most six chains of four sums. It also holds two bias words per octet, at most eight, and a row offset. A solver thread holds a
row's eight logits, its eight values and eight gains.

### The stamps

The stamped decode arm (`produce_decode_kernel`'s `Stamp` at 1, [stamps](../../specs/measurement/stamps.md)) holds warpline's
cursor in registers: a row is `DecodeStamps::kCap` entries, and `csrc/fsla/src/produce_decode/blackwell/decode_stamps.h`
states the sites, their names in a record and the warps' roles. `DecodeCursor` is the cursor at the arm's level, every
call of it nothing in the unstamped arm.

| Warp | Stamped | Record's name |
| --- | --- | --- |
| Every warp | Its first instruction and its last, a mark each on both clocks | `launch.begin`, `launch.end` |
| Every warp | The entry: the barriers' set-up and the CTA's rendezvous | `phase.entry` |
| Supply | The first four copies of a unit's first pass, each as it is issued | `phase.supply`, `op.copies.issue` |
| Projector | A unit's projection, the wait for each of a pass's first four copies inside it, and its arrival with the sums | `phase.project`, `barrier.copy.wait`, `barrier.sums.arrive` |
| Solver | Its wait for a unit's sums, then its solve and stores | `barrier.sums.wait`, `phase.solve` |

Between a unit's work and the next a warp's phase is `await`. Units past a tile's fourth and copies past a pass's
fourth stamp nothing, so a row holds a tile of any length. A solver's wait is at a named barrier, and a clock read does not wait for one: the stamp that ends
the wait follows `warpline::after_wait()`. The three projector warps' arrivals are the release of a unit's sums, and a
copy's landing is what a projector's wait for it ends on. The stamped arm's solver threads take 80 registers, the eight
more holding the cursor beside a row.

## Prefill activation and bias pullback

The private activation fixture isolates the first part of the
[producer pullback](../../specs/kernels/prefill-backward.md#support-and-precision).
The fixture times activation and bias reduction independently. The production
entry also runs the hidden and weight contractions for their requested edges.

### Storage and panel sizing

Let R be all packed columns per writer, including enabled gain columns. Let P be
the number of requested route and gain bias columns per writer. For H writers,
one physical tile contains 64 tokens from one sequence. Its BF16 gradient rows
have a pitch of H times R rounded up to 16 columns. They are absent when neither
the hidden nor the routing weight gradient is requested. Each tile also has H
times P FP32 partials. A value-weight-only request uses neither region.

The activation binding keeps all BF16 rows first and all bias partials after
them in one private allocation. The row region, when present, is a multiple of
128 bytes. The allocation needs 128-byte base alignment with rows, float
alignment with partials alone and no alignment overhead when empty.

`PanelLayout::select` chooses the minimum number of panels that fit the backing
allowance after alignment. For T tiles, capacity limit L and N equal to the
ceiling of T divided by L, it charges only C equal to the ceiling of T divided
by N. Split the tiles into N contiguous ranges, the first T modulo N ranges
one tile longer than the rest. Because C is at most L and N times C is at
least T, using C in place of L gives the same N. `PanelLayout::recover` uses
that identity to validate and reconstruct the schedule from the payload view.
The production `WorkspacePlan` also prices the optional packed value panel and
split reduction buffers. It validates the same byte-view round trip before
launching. Tiles from consecutive sequences may share a panel. The physical token index
of a plane resets at each batch boundary.

### Activation workers

`Program::add` assigns each distinct solve one output span and one launch group
by aligned digit width. The write owns its tied reads. Each gained use owns its
own trailing gain column. The maximum source can be an ungained tied reader or
an independently saved maximum. Selecting it precedes filtering for gain-only
requests. The host binds the first contributing gradient plane and writer
stride. Subsequent uses of this solve can only be reads.

One CTA takes a solve, a writer and a tile. Four warps divide each warp into
subgroups of min(32, aligned width / 4) lanes. Each lane takes four consecutive
digits at a time. The widest rows use two such vectors, 128 digits apart.
With 16 digits each subgroup owns two tokens 32 apart. With 256 digits a
subgroup occupies a warp and owns 16 tokens four apart. A lane loads each of
its token support words once per 32 tokens. The vector loads require 16-byte
alignment of gradient and mask rows. The four-byte digit loads use the existing aligned producer planes.

Decode each digit to a unit-max fraction and use the ungained maximum for each
gain dot and entmax 1.5 Jacobian weight. Use solver bits for masked activation
membership, including sparsemax digits stored as zero. A zero digit gives
softmax and entmax 1.5 zero numerical weight. Reduce each gain dot as its use
passes. Reduce the Jacobian weight sum and weighted cotangent together, then
apply the Jacobian to the combined incoming uses. Softmax also uses the
inverse weight sum on the outside of its Jacobian. The local tree folds
the far half of a lane's vector into its near half before XOR exchanges within
the subgroup. Every lane participates through the last shuffle. Accumulate
bias in FP32 before publishing BF16. A width-5 solve reads an aligned vector
but writes only five logical columns. The final solve on the last writer
alone clears the row pitch tail.

### Bias exchange and lifetime

Each group publishes bias partials once to its own shared rows. A routing
store covers four consecutive words per lane. Eight lanes fill 32 consecutive
banks. Gain side s maps to s XOR the group's starting lane in the warp.
For a fixed store, groups use disjoint bank intervals. For a fixed read, XOR
permutes the side indices. The same map reverses the permutation. The
`disjoint_gains` check covers every group size and side, including side 16.

A single CTA barrier orders all stores before the final column owners read
these rows. No subsequent writer reuses the exchange. Only requested partials
are written or consumed. After the last width launch, one thread per bias
column reduces four interleaved FP32 sums over the panel's tiles. It adds the
prior destination once. Caller-stream ordering protects panel reuse across
launches and graph replays. No CTA barrier is used for a cross-launch lifetime.

### Packed gradient stores

Each worker retains the FP32 bias contribution before rounding the projection
gradient. A lane holding one four-digit vector publishes aligned BF16 pairs
inside that vector. The row pitch is a multiple of 16 elements. The writer
and solve offsets determine whether the first digit has an even or odd
element address. An even start permits two adjacent word stores. An odd
start uses a leading halfword, a word for the middle two digits and a final
halfword. Each store is limited to the logical span. A last unpaired digit
uses its own halfword. No store crosses a solve or writer boundary.
The resulting row retains the packed projection order and the existing pitch.

For a two-vector lane, repeating pair selection and edge checks across both
vectors costs more issue work. Each digit retires directly with its own
predicate instead. Both choices use the same subgroup assignment, reduction
order and FP32 bias exchange. The launch selects the worker from the aligned
width alone.

## Prefill hidden gradient

The private hidden projection uses the same packed panel as activation.
A CTA owns 128 physical rows by 128 hidden columns. One tensor accumulator
holds the routing product followed by the value product. The final add
uses the layer's FP32 destination. The token rows are dense. The batch
stride can span a larger parent. A warp owns 32 adjacent physical rows,
so it stays within one sequence even when a CTA crosses the boundary.
Only logical token rows and live hidden columns receive the sum. Caller
stream order serializes writes by successive writer blocks.

### Supply and tensor issue

Warps four and five handle issue and supply independently. Each stage
covers 64 contracting columns. Three 32 KiB slots leave room for two CTAs
per SM and allow two later loads to overlap the current contraction.
A fourth slot would exceed the two-CTA shared budget. The supply warp
copies a 128-row BF16 panel and two 64-row by 64-column weight slabs.
The panel has K-major rows. The slabs have contiguous hidden columns
and an MN-major tensor descriptor. Both use 128-byte swizzling.
The packed panel ends at the pitch, with a cleared tail. The weight
maps end at the true contraction widths. Tensor copies zero-fill
overhangs in K, hidden columns and physical panel rows.

For values the supplier copies only the weights. Warps zero through
three load the FP32 value gradients and round pairs once to BF16.
Sixteen lanes cover a value row, four floats each. Adjacent lanes
share a 32-byte sector and supply the two halves of one shared vector.
After packing the current values, the workers load the next set before
waiting for their slot. The first two sets can overlap routing. The issuer signals when every
routing stage has issued. The converters join the reuse sequence
there, so a free phase from an earlier lap cannot authorize a write.
Both supplier and converters wait for the previous tensor read of
their slot. Copy completion publishes the TMA operands. A separate
barrier counts the four converter warps after their proxy fences.
The issuer waits for both publications on value stages. It issues
four 16-wide steps per stage and releases that slot by tensor commit.
The physical slot follows the combined ordinal. The converter
barrier follows the value ordinal alone.

### Final addition

A final tensor commit permits both reading the accumulated result
and reusing the first operand slot as four warp-private pages.
Each warp issues destination loads for two 32-column groups together.
It reads 32 columns per lane from its tensor rows at a time. The page
permutes eight 16-byte vectors by XOR with the low three row bits.
The writing wavefront spans eight rows at one vector index. The
reading wavefront spans eight vector indices at one row. Both
cover the eight vector banks once. Warp joins protect publication
and reuse. Each lane adds and stores a contiguous quartet. A scalar
access arm covers weaker alignment, odd batch pitches and even
value widths that end inside a vector. All warps join before the
issuing warp returns the tensor allocation.

## Prefill weight gradients

The private weight projection shares the hidden projection's tensor issue,
value conversion and additive drain. Its grid covers disjoint routing and
value parameter rows. Each CTA owns 128 parameter rows and 64 or 128 hidden
columns. Value rows restart at zero after the last routing tile. A disabled
family occupies no tiles. Each owner reduces all physical token tiles in the
current panel before adding once to its FP32 destination. Caller stream
order preserves the additions across panels.

The contraction visits 64 tokens per stage. Both operands use MN-major
descriptors. The packed routing gradient occupies two swizzled 64 by 64
slabs. The hidden operand uses one or two such slabs. The supplier maps
the physical tile index to a batch and token offset. The hidden tensor
map retains the input batch stride and stops at the logical token count,
so the padded rows of the reduction multiply zero. The routing gradient
starts at the panel origin. Each output family guards its own final row.

For a value tile the four converter warps replace the routing copies.
Warps zero and one cover both halves of the token range for the first
64 channels. Warps two and three cover the next 64 channels. Each lane
reads four adjacent FP32 values from a row and writes the corresponding
BF16 half-vector. Conversion starts on the first visit, so its publication
and reuse phases follow the same ordinal as supply and issue. Routing
tiles have no conversion dependency. The final tensor commit releases
the accumulator for the same warp-private relayout as the hidden gradient.

The weight diagnostic can split value tiles into contiguous token slices.
The residual workspace allowance pays for one FP32 partial plane per
additional slice. Each slice covers its share of the physical panel,
with one extra token tile for each of the first slices when needed.
Slice zero adds into the destination. The remaining slices write
disjoint partials without loading prior destination values. The
caller stream orders the finish after all projection CTAs. Each finish
thread loads the partials for one element, adds them in slice order
and stores once. The partial planes can be reused after that finish.

The private projection comparison can prepare a common BF16 value panel
before launching the two projections. It rounds the existing FP32 values
once to the same BF16 representation as the converters and zeroes the
padding at the end of each row. dX uses a K-major shared tile and dW
uses two MN-major slabs from that same panel. For split weight tiles,
the value map starts at the panel-local slice origin. The hidden state
map still uses the absolute physical token tile. In the packed arms,
the copy barrier publishes both operands. The issue warp needs no
converter publication or startup handoff. The timed comparison
includes conversion, both projections and the ordered finish.

Routing weights can use the same split and finish in the private
projection comparison. The grid divides by the selected family's
own output tile count. The Z map advances to the panel-local slice
origin, and routing and value partials occupy disjoint regions. The
host charges route slices first and funds value slices from the
remainder of the diagnostic allowance. Each family with more than
one slice gets its own ordered finish.

The bias reduction can split its tile-major partials into four
contiguous intervals and fold the resulting sums into the existing
destination in interval order. Its private scratch holds four FP32
values per output column and is reused across panels. If the
allowance cannot fund that storage or the panel has fewer than four
tiles, one CTA interval per output range uses the original reduction.

The private workspace comparison applies the same cap to both
projection paths. The direct path can devote those bytes to a larger
routing panel. When packing values reduces capacity, the packed path
uses shorter balanced panels and reuses each buffer after both
projections complete on the caller stream. Its timing includes
activation and bias, packing, both projections and the finishes.
