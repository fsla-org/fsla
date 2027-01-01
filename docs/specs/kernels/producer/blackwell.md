---
id: kernels/producer/blackwell
spec: One Blackwell CTA owns up to two token blocks of a write head, projects each tile of the head's columns with tcgen05 into tensor memory a lane a token, hands the sums to registers and solves each token's rows in a thread; a decode call has a form of its own, a CTA a tile of a head's rows for up to 16 sequences, projected by register tensor steps and solved across a warp's lanes.
applies-to:
  - "fsla/ops/produce.py"
  - "csrc/fsla/src/produce_prefill/blackwell/**"
  - "csrc/fsla/src/produce_decode/blackwell/**"
  - "csrc/fsla/src/produce_prefill/produce_prefill.cu"
  - "csrc/fsla/src/produce_decode/produce_decode.cu"
  - "csrc/fsla/src/common/produce/**"
  - "csrc/fsla/src/common/plan/produce_geometry.h"
  - "csrc/fsla/src/common/plan/produce_layout.h"
guide: docs/guides/blackwell/producer.md
---
## What

The [producer contract](../producer.md) fixes the launch, its outputs and its tolerances. On `sm_100a` a CTA occupies one
SM. A TOKEN BLOCK is 128 consecutive tokens of one sequence, two routing tiles; a lane of tensor memory is one of its
tokens. A ROW is one level of the write or of one read term for one token: its logits, at most 256. A COLUMN TILE is a
run of one write head's projection columns, whole rows, at most 256 wide. A GROUP is one column tile for a CTA's token
blocks, an accumulator a block. A STAGE is 64 of the hidden width: a group's slice of each block's hidden states and of
the tile's weights.

The raw launch checks operand byte ranges before clearing counters or launching either form.
The hidden input range extends from the slice origin through the end of the last sequence,
including any gaps between sequences. Every nonempty output must be disjoint from all input
ranges and other outputs.
Read-only inputs can share storage. Decode's routing and gain bias reads extend back to the
16-byte boundary of each map's origin. No output may occupy that prefix. The read ends at
the logical end of the slice. Prefill reads only the declared bias elements. Disjoint byte
ranges within one allocation are valid.
The digit, scale, mask and optional residual lists each hold a write plane and then a read plane
per level. The solve codes follow side order, with the write first and each read term in turn.

### Ownership

A CTA owns one sequence, one write head and a RUN of that sequence's token blocks, for every column of that head: its
levels' rows, its gains and its values. It takes the run two consecutive blocks at a time, a PAIR, and a pair's blocks
share each weight stage; where the call's pairs would put a CTA on at most half the card's SMs it takes one block at a
time, so a short call reaches twice the SMs. It walks its pairs in turn as one pipeline: a pair's last rows are solved under the next
pair's first steps, as a tile's are under the next tile's. A sequence's odd last block is a pair with one live block,
the same body: the CTA arrives on the absent block's hand-offs and issues none of its steps. A block's lanes past the
call's tokens store zeros where their routing tile is the call's and nothing elsewhere. No CTA waits on another. CTAs
join only within a writer through that writer's density counters.

The launch splits a sequence's pairs evenly into runs, as many a write head as put a CTA on each of the card's SMs, and
at least one. It orders the CTAs so that those running together read operands the L2 holds: the heads are taken in
groups whose weights fit the card's L2, and within a group the CTAs of one run are consecutive.

### Roles

| CTA warps | Owned work | Why warps of its own |
| --- | --- | --- |
| 0–7 | Eight solver warps, two a lane quarter, take a group's sums out of tensor memory and turn each token's rows into digits, scales and mask words. The stores, the values and the density's counts ride in their chain. | A hardware constraint: a warp reaches only its own lane quarter of tensor memory, and a group's sums for a lane exceed one thread's registers. |
| 8 | One issuing lane orders every tensor step of the CTA and commits each stage. | A hardware constraint: one thread issues the tensor steps, back to back only where its warp issues nothing else. |
| 9 | One supply lane copies each stage's hidden-state slices and its weight slice into shared memory. | An independent chain: copies from global memory, a stage's release following no other role's waits. |
| 10–11 | No role. | |

### The nest

A CTA runs its head's column tiles in turn for each pair of its run. For a tile it walks the hidden width a stage at a
time, and within a stage the pair's live blocks.

1. **Stage.** The supply lane copies a stage of hidden states for both blocks together, or for one block on
   a single-block call. It also copies the tile's weight slice. The tensor maps preserve the caller's layout
   and fill zeros past the hidden width and sequence length, including an absent final block. A tile can
   take routing weights, value weights or both. Its biases form the weight slice of one further step
   against a block of ones written at entry.
   The prefill supply warp loads the routing biases a tile ahead. It subtracts each logical row's
   maximum bias and splits each centered FP32 number into three BF16 pieces before writing shared
   memory. If the leading BF16 round would overflow, use the most negative finite BF16
   and truncate the middle piece toward zero so the bias add stays within FP32.
   A centered difference below the finite FP32 range saturates at the FP32 minimum.
   Cancellation that needs the magnitude of such a difference is outside the prefill
   projection's range. The prefill solvers add the gain biases to the gain sums.
2. **Project.** The issuer steps each live block's hidden-state slice against the stage's weight slice into that
   block's accumulator, and commits the stage. The first hidden step overwrites the accumulator. The rest
   accumulate. Each live block adds the routing bias once, after its last hidden step, so a large common
   bias cannot erase separate small contributions before they sum.
3. **Hand over.** After a tile's last commit the solver warps load each accumulator's rows into registers, which frees
   its columns: the registers are the second buffer. An accumulator is released once its own rows are held, and the next
   tile's first step into it waits for that release alone. A tile's rows are held in order as far as the threads' room
   goes. A row past that room, or wider than a thread holds, stays in tensor memory and is swept from there, and its
   accumulator is released after its last sweep. Each solver warp synchronizes after its lanes' tensor fences
   and before one lane signals release.
4. **Solve.** Each thread solves its tokens' rows alone: a lane is a token, so no value crosses lanes. A row's logits
   past its logical width are absent from the solve. A softmax row takes its max, an exponential a logit and their
   sum. An entmax 1.5 or sparsemax row takes its max and sweeps of sums at a threshold. A sweep moves the threshold to
   the exact one of the logits above it, so a threshold is exact once that set is the sweep before's: a warp sweeps
   its rows until every row's count of such logits repeats, 16 sweeps at most
   ([the pass cap](../producer.md#the-solve)), and a row the cap ends keeps its last bound. The row's largest value is
   its scale.
5. **Quantize and store.** A thread writes a contiguous row at the [aligned width](../producer.md#aligned).
   Width 16 takes one 16-byte store. For wider rows the thread pairs consecutive chunks in a 32-byte
   store. The last partial chunk can pair with a wholly padded chunk. Saved residues follow the same
   layout. Each chunk still produces its own mask words before the paired store.
   A term's first level multiplies its scale
   by the term's gain, the softplus of its gain column's sum with its bias; the gain columns ride in the head's first
   tile and a thread holds its tokens' gains for the head's other tiles. A [tied](../../interface/routing.md#tied-copies)
   level's digits are the write level's, stored again in the term's plane with the term's own scale. A level whose
   activation can make exact zeros also gets its [mask](../../interface/masks.md#mask-bit): one ballot a digit column
   across the warp's 32 tokens is the mask word. A valid token contributes a bit if its centered
   logit exceeds the final threshold, before squaring and rounding. The arm with the
   [lo plane](../../precision/lo-plane.md) saves signed residuals, gains and the ungained maximum
   of each level-zero solve with gains on every use.
6. **Values.** The value columns ride in one of the head's tiles and take no solve. Their sums round once to BF16 and
   are stored from registers, token-major.
7. **Density.** Each sequence and write head has its own counters. For each masked row a
   solver warp adds the count of active bits in its structural mask. Each CTA signals completion once.
   Warp zero of the last CTA for that writer writes the writer's [density](../../interface/density.md#rows)
   matrix in parallel. A level [without a mask](../../interface/masks.md#no-mask-dense) takes its
   byte from the declaration. A tied read shares the write count.

### The tensor step

The step is single-CTA with M = 128, one lane a token.

| Step | Operands | N | K | A | B | Destination |
| --- | --- | --- | --- | --- | --- | --- |
| Projection | BF16, FP32 sums | The tile's columns, a multiple of 8 up to 256 | 16 of hidden a step, four steps a stage | A block's hidden states in shared memory | The tile's weights in shared memory | The block's accumulator |

Both operands are K-major as the caller holds them, a stage's line 128 bytes under the 128-byte swizzle. One lane is
elected for the call and issues every step. A commit group is one stage's steps for the live blocks.

### Hand-offs

- Supply to issuer: a stage full, its hidden-state slices and its weight slice landed. A stage is reusable after the
  commit of its steps.
- Issuer to solver warps: a tile's last commit, which hands over its accumulators.
- Solver warps to issuer: an accumulator's release, once its rows are held or swept.

A solver warp solves the rows it holds as soon as it holds them, under the next tile's steps, and no hand-off paces
them: a row's solve spaces its own stores.

The issuer never waits on the solvers while a step can be issued: a tile's steps into a released accumulator run while
the other accumulator's rows are still being taken. The supply runs ahead across a tile's end.

### Tensor memory

One allocation of 512 columns, 128 lanes.

| Tenant | Columns | Last use |
| --- | ---: | --- |
| A block's accumulator, two | The tile's columns each, at most 256 | The solvers' load of its held rows, or the last sweep of a row left in place |

### Registers

The CTA enters at 168 registers a thread and moves them between its warpgroups, one count a warpgroup.

| CTA warps | Registers a thread |
| --- | --- |
| 0–7 | 232 |
| 8–11 | 32 |

A solver thread holds up to 176 words of its lane's handed-over rows, beside its working values and its tokens' gains.
Two threads share a lane, so they hold 176 columns of each of two blocks.

### Shared memory

The barriers and tensor memory base occupy a fixed tile, as does the block of ones. The hidden width,
routing widths, depth and G determine the stage layout at launch. Each stage reserves 16 KiB per block
of the step and 128 bytes per weight column. The launch function makes three decisions.

1. The tiles: runs of whole rows no wider than 256 columns, the gains in the first and the values in any one. Of the
   cuts it takes the fewest tiles, which moves the fewest operand bytes a multiply-add, a block's hidden-state stage
   being read once a tile and a weight stage once a group; then the fewest rows past the threads' room; then the
   narrowest widest tile.
2. The ring: the most stages that fit shared memory, the same number ahead for the hidden states and the weights, and at
   least two.
3. The head groups of the CTAs' order, from the weights' bytes a head and the card's L2, and the runs and the blocks
   a CTA takes at a time, from the card's SMs.

Every call of the contract fits: a stage's bytes do not depend on the hidden width, and a call's cost grows a tile and a
stage at a time. No path depends on a density, a mask or a row's values.

### The decode form

A [decode call](../producer.md#decode-mode) is one token a sequence, and it makes no mask and no density. The decode
kernel has its own launch arguments, storage and stamp matcher. An OCTET is eight of a head's
projection columns. A DECODE TILE is a run of a head's rows, each whole and a first level's with the head's gain
columns, or a run of the head's value octets. A PASS is up to twelve octets of a row or of the values.

**Ownership.** A CTA owns one write head, up to 16 consecutive sequences and one decode tile. The launch cuts a head
into as many tiles as put a CTA on each of the card's SMs, at most a tile a row and a tile a pair of value octets, and
at least one. No CTA waits on another, and none joins another.

**Roles.**

| CTA warps | Owned work | Why warps of its own |
| --- | --- | --- |
| 0–2 | Three projector warps step the tile's rows in turn: each takes every third octet of a pass from shared memory and accumulates it in registers. | A hardware constraint: the tensor pipe takes twelve chains of steps to fill, and their operands exceed one thread's registers. |
| 3 | One supply lane copies the hidden states, weights and biases of each pass into shared memory. | An independent chain of irregular work: copies from global memory, a copy's release following no other role's waits. |
| 4–19 | Sixteen solver warps, one a sequence, turn each row's sums into that sequence's digits and scales and store them, and round and store its values. | An independent chain: a row's solve follows the hand-off of its sums, and the next row's projection does not wait on it. |

**The nest.** A CTA takes its tile a row at a time, and a row a pass at a time.

1. **Stage.** The supply lane copies the group's hidden states and the pass's weight columns by tensor-map tile
   copies, as the caller holds them: nothing is widened or transposed, and a copy fills zeros past the hidden width and
   for a sequence the call does not have. Where the hidden width is a multiple of 64 a copy carries several stages of
   it. The launch reserves room for at least two copies. Any other hidden width takes one stage per copy.
   The first copy of a pass includes its routing and gain biases where present. Its ready and release edges
   cover those boxes too. Value columns have no bias.
2. **Project.** A projector warp steps its octets of a pass a stage at a time. It loads a stage's operands from shared
   memory into registers, 16 bytes a thread a load, and an octet's steps are chains of register tensor steps.
   Each projector uses the same maximum routing bias for the entire logical row across all passes.
   It subtracts that maximum from each routing bias and adds the difference after summing the chains.
   Gain columns receive their original FP32 biases.
3. **Hand over.** The projectors store a row's sums in shared memory, one of two slots. A slot is reusable once every
   sequence's solver has read it.
4. **Solve.** A solver warp takes its sequence's already biased sums, an octet a lane, and solves the row across its
   lanes: a lane's own sums, then reductions across lanes. The arithmetic and the sweeps' end are the form's above. A
   row's solve runs under the next row's projection.
5. **Store.** The warp writes adjacent octets of the [compact row](../../interface/bundle.md#decode-tile),
   the scale, each tied term's copy with that term's own scale, and a first level's scale times its term's gain. The
   value octets take no solve: their sums round once to BF16 and are stored.

**The tensor step.**

| Step | Operands | M | N | K | A | B | Destination |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Projection | BF16, FP32 sums | 16 sequences | An octet | 16 of hidden | Hidden states in registers | Weights in registers | Registers |

**Hand-offs.** At entry the supply makes the copies' barriers and every other warp waits for that at a named barrier;
the supply waits for no warp, and its tile's first copies are issued before it takes its registers. Supply to
projectors: a copy landed. Projectors to supply: a copy released. Each is a transaction barrier. Projectors to solvers: a row's sums full. Solvers to projectors: the row's slot free. Each of these is a named
barrier of every warp but the supply's, so a waiting warp is parked and issues nothing.

**Registers.** The CTA enters at 96 registers a thread. Warps 0–3 take 160 and warps 4–19 take 72.

**Stamps.** The public decode descriptor selects the unstamped kernel. Internal measurements can request
[coarse stamps](../../measurement/stamps.md). Prefill has no stamp field. A stamped warp marks its launch's
two edges and, over its tile's first four units, its role's phases: the supply a unit's first copies as it issues
them, a projector its wait for each of them and its arrival with the unit's sums, a solver its wait for those sums. In
the stamped arm warps 4–19 take 80 registers, the rest the CTA has.

**Shared memory.** The copy barriers occupy a fixed tile. The launch divides the remaining tile once.
It reserves two slots of row sums, each large enough for the widest unit including its gains, then assigns the
rest to the copy ring. The widest pass determines each stage's size. Each ring position also has space for
the call's routing and gain bias boxes. The hidden width and remaining space
determine the number of stages in a copy and the number of copies in flight.

**Cost as it scales.** A CTA's projection is its tile's octets times a sixteenth of the hidden width in tensor steps,
and a pass's copies fall as a copy's stages rise. A hidden width that is no multiple of 64 takes a copy a stage.
Sequences past 16 take further CTAs, and CTAs past the card's SMs take further waves. The launch cuts a head's tiles
for a call that has the card to itself: sequences that arrive together at one layer are served as one call, a batch the
caller forms, whatever their context lengths.

### Architecture features

- Tensor memory of 128 lanes and 512 columns, its loads a warp's lane quarter.
- tcgen05 single-CTA BF16 steps with FP32 sums at K = 16, both operands in shared memory; commit groups arriving on
  barriers.
- Tensor-map tile copies from global to shared memory with a 128-byte swizzle.
- The warp ballot, the base-2 exponential and logarithm, and FP32 to BF16 rounding.
- Integer reductions from registers into global memory, and a returning integer add for the join.
- Per-warpgroup register reallocation and transaction barriers.
- For the decode form: register tensor steps of 16 by 8 by 16 with BF16 operands and FP32 sums, warp shuffles, and
  tensor-map tile copies of a four-dimension view of an operand, with unswizzled FP32 bias boxes.

### Irreducible work

Each cell has 16 write heads, 64 value channels, 65,536 tokens of one sequence and untied read terms, every term with
its gain. The labels give the routing's widths, the read terms, the hidden width and the seed.

| Cell | Columns a head | Bytes read | Bytes written | Projection FLOPs | Rows solved | Logits solved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 × 256, four terms, hidden 1,024, 7301 | 2,629 | 220,364,800 | 3,028,287,498 | 5,645,734,510,592 | 10,485,760 | 2,684,354,560 |
| 256 × 256, four terms, hidden 4,096, 7302 | 2,629 | 881,459,200 | 3,028,287,498 | 22,582,938,042,368 | 10,485,760 | 2,684,354,560 |
| 256 × 256, four terms, hidden 8,192, 7303 | 2,629 | 1,762,918,400 | 3,028,287,498 | 45,165,876,084,736 | 10,485,760 | 2,684,354,560 |
| 32 × 64 × 32, four terms, hidden 1,024, 7304 | 709 | 157,450,240 | 910,163,983 | 1,522,565,906,432 | 15,728,640 | 671,088,640 |
| 32 × 64 × 32, four terms, hidden 4,096, 7305 | 709 | 629,800,960 | 910,163,983 | 6,090,263,625,728 | 15,728,640 | 671,088,640 |
| 32 × 64 × 32, four terms, hidden 8,192, 7306 | 709 | 1,259,601,920 | 910,163,983 | 12,180,527,251,456 | 15,728,640 | 671,088,640 |
| 16 × 16 × 16 × 16, four terms, hidden 1,024, 7307 | 389 | 146,964,480 | 574,619,668 | 835,371,139,072 | 20,971,520 | 335,544,320 |
| 16 × 16 × 16 × 16, four terms, hidden 4,096, 7308 | 389 | 587,857,920 | 574,619,668 | 3,341,484,556,288 | 20,971,520 | 335,544,320 |
| 16 × 16 × 16 × 16, four terms, hidden 8,192, 7309 | 389 | 1,175,715,840 | 574,619,668 | 6,682,969,112,576 | 20,971,520 | 335,544,320 |
| 16 × 16 × 16 × 16, one term, hidden 4,096, 7310 | 194 | 562,298,880 | 310,378,504 | 1,666,447,310,848 | 8,388,608 | 134,217,728 |
| 16 × 16 × 16 × 16, sixteen terms, hidden 4,096, 7311 | 1,169 | 690,094,080 | 1,631,584,324 | 10,041,633,538,048 | 71,303,168 | 1,140,850,688 |

- Columns: with G terms and ΣB the sum of the level widths, `(1 + G)(ΣB + 1) + d_v`: each level of the write and of each
  term, a gain a term, and the values.
- Bytes read: the hidden states once, `T × hidden × 2`, and each head's weights once, its columns `× hidden × 2`. The
  biases are a few bytes a column. A head's weights read again by each of its CTAs, and a block's hidden states read
  again for each tile, are execution costs of the tiling.
- Bytes written, a token and head: `(1 + G) ΣB` digit bytes at the aligned widths, 4 bytes of scale a row and `2 d_v` of
  values; a 32-bit mask word for each 32 tokens and digit of a level that can make zeros, here half the levels of each
  side. Each sequence and write head also writes `(1 + G) D` density bytes per step.
- Projection: each token, head, column and element of the hidden width is one multiply-add, two FLOPs.
- Rows: one a token, head and level of the write and of each term, `(1 + G) D`; its logits its level's width. A row
  needs its max and the sums its activation's threshold or normalizer takes. The semantics require no particular number
  of passes, and no reduction across tokens but the density's counts.

A decode call of one sequence, 4 write heads, 4 read terms and 64 value channels, by its routing and hidden width:

| Call | Columns a head | Bytes read | Projection FLOPs | Rows solved | Logits solved |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 × 16 × 16 × 16, hidden 1,024 | 389 | 3,188,736 | 3,186,688 | 80 | 1,280 |
| 16 × 16 × 16 × 16, hidden 2,048 | 389 | 6,377,472 | 6,373,376 | 80 | 1,280 |
| 16 × 16 × 16 × 16, hidden 4,096 | 389 | 12,754,944 | 12,746,752 | 80 | 1,280 |
| 32 × 64 × 32, hidden 2,048 | 709 | 11,620,352 | 11,616,256 | 60 | 2,560 |
| 256 × 256, hidden 2,048 | 2,629 | 43,077,632 | 43,073,536 | 40 | 10,240 |

The same formulas at one token: the hidden state's `hidden × 2` bytes and each head's weights once, a multiply-add a
head, column and element of the hidden width, and a row a head and level of the write and of each term.

## Why

Blake (2026-12-18), on the cells the producer is built and timed at: "can we just have depth 2,3,4, with balcned, across
like 16 heads with 4 terms per head, as our representaive cells? each over like 1024, 4096, 8192, and using 65k tokens?";
on a sweep of the read terms beside them: "i think term sweep is ok, lets add it too".

Blake (2026-12-18), on operands narrower than BF16: "i guess it would be unfair for us to use it and compare vs FA that
doesnt unless we ahve a real architectural reason its safer for us and not them".

Blake (2026-12-18), on projecting one group and then solving it as steps in turn: "why can it not be pipelined / double
buffered? as per the guidance every part should be thought of as a pipeline and not serial steps"; on the registers that
hold a group: "typically pipeline is bound by its bottlenekc. if register is bottleneck,t hen typically you sclwe down
pipeline".

Blake (2026-12-19), on the depth-four cells as the producer's time and floor cells with depths two and three timed
beside them, a thread a token for the forward solve, the issuing lane and the supply lane as roles of their own, entmax
as a fixed count of sweeps, and the shared primitive wrappers the design needs: "1 to 5 is ok".

Blake (2026-12-19), on eight solver warps for the registers a group's sums need, the launch function cutting the tiles
for the fewest bytes a multiply with up to two token blocks a group, and the hand-over to registers as the form, an
accumulator at a time, a row too wide for a thread swept in place: "eight, yes and yes".

Blake (2026-12-19), on a fixed count of sweeps, a row past it keeping its last bound, the oracle's cells holding the
count and the CPU replay a study outside the repository: "so we accpet the potential quality loss. thats fine. i think
this is using things as they should be. oracle checks quality, thats its job, cpu sutff is deisng time scratch".

Blake (2026-12-19), on eight sweeps as sparsemax's count: "1 ok".

Blake (2026-12-19), on six sweeps for entmax 1.5, each a step that takes no count of the logits above the threshold, in
place of four that do: "ok".

Blake (2026-12-20), on a solver thread holding 176 words where 192 do not fit its registers: "Ok to change"; on the
card's L2 as a device fact of the registry, for the head groups: "Add it".

Blake (2026-12-20), on a CTA walking several pairs of token blocks in turn, so that a pair's last solve runs under the
next pair's projection: "That's fine, isn't that how CTAs are supposed to work"; on a sequence's pairs split evenly into
runs, as near one wave of the card as the grid allows: "Your rule sounds fine too".

Blake (2026-12-20), on removing the hand-off that paced the solvers' rows a stage at a time, which timed slower on
every cell than solving the rows as soon as they are held: "ok".

Blake (2026-12-21), on a CTA taking one block at a time where the call's pairs would leave half the card idle, a
launch argument the launch function decides from the descriptor: "i see so it is something the matcher could decide wrt
one block rule from the descritpori"; on building it: "123 sound good".

Blake (2026-12-21), on the count of sweeps: "I don't have a strong preference on number of sweeps. Treat it as a free
axis as long as quality is ok".

Blake (2026-12-21), on a form of its own for a decode call: "The second form for decode is fine"; on register tensor
steps for its projection, against plain multiply-adds: "Register tensor is fine"; on its ownership, its projector
warps and sixteen solver warps with the rows' sums handed between them, the solve across lanes, its registers and the
whole routing tile written by the CTA: "I think the cta design looks for 2 to 6"; on a decode call then leaving the tile's
other lines unwritten: "2 a is fine".

Blake (2026-12-21), on the decode form's projection staged through shared memory by a supply role, as the form above
stages its own, in place of operands loaded from global memory into registers: "option 2 sounds fine"; on three
projector warps with the supply on the fourth, and on a hidden width that is no multiple of 64 taking a copy a stage:
"1 ok 2 ok".

Blake (2026-12-21), on an entmax 1.5 or sparsemax row swept until its count of logits above the threshold repeats, in
place of a fixed count, after a row of plateaus left four sweeps 13% off its scale: "you are basically saying we hold the
support nad just sweep until the new sweep setp is same as last support?"; told yes, capped at the contract's 16: "ok as
long as it can be cheap."

Blake (2026-12-22), on one decode call holding a CTA on every SM, so calls on separate streams run one after another:
"i think its reasonable to say you just need to batch yourself."

Blake (2026-12-22), on a stamped arm of the decode form, to place the time of a call that its counters do not: "ok to
stamp thigns if you need to btw".

Blake (2026-12-22), on copying decode biases with the first copy of each pass, adding them in the
projectors, and keeping the prefill supply warp's conversion of the routing biases: "accept".
