# Blackwell producer layout and scheduling

The stage graph of the [Blackwell producer](../../specs/kernels/producer/blackwell.md): what each role does in its steady
state, what it waits on, what is in flight ahead of use and the registers that holds. The spec names the units used here: a
token block, a row, a column tile, a group and a stage. A stage is the steady-state window of the supply and the issuer, a
tile that of the solver warps.

## Launch decisions

The launch function (`csrc/fsla/src/common/plan/produce_layout.h`, `ProduceLayout::cut`) decides these from the call's
hidden width, its logical widths, its gains and its value width, and the launch hands them to the kernel as arguments.

| Decision | Rule |
| --- | --- |
| A head's columns | Its routing weights' columns in their order, the levels at their logical widths, then its value columns |
| A tile | A run of whole rows in that order, at most 256 columns; the head's gain columns lead its first tile and its value columns close one tile. A tile's runs each start on a column that is a multiple of 8: the gains pad to 8 and the values start on the next 8. A tile's last 16-word load stays inside 256 columns |
| The cut | The fewest tiles; of the cuts with that count, the fewest rows past the held rows; of those, the one whose widest tile is narrowest |
| A step's N | The tile's columns rounded up to 8; the columns past the tile's are summed and never read |
| Live blocks | Two, or one for a sequence's odd last block |
| A slot | 16,384 bytes a live block and 128 bytes a column of the head's widest tile |
| Ring depth | The most slots that fit the stages tile, up to the eight the barriers are declared for, and at least two |
| Held rows | Each of a tile's rows in order where the thread's eleven 16-word chunks still take it, a row the chunks its width rounds up to. The gain columns and the value columns are never held as rows |
| A share | The held rows spread evenly over the next tile's stages but the last, which takes what is left |
| Head groups | As many heads as their weights fit half the card's L2, and at least one |
| Runs | A sequence's pairs of token blocks split evenly, as many runs a write head as put a CTA on each of the card's SMs, at least one and at most a run a pair |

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
| Bias lines, two | 256 lines of 16 bytes, a column's FP32 bias as three BF16 pieces that sum to it exactly and five zeros: the first eight elements of the bias step's B operand | By warp 9, a tile ahead |
| Zeros | 256 lines of 16 bytes: the last eight elements of both operands of the bias step | At entry |
| Stages | The ring's slots: each live block's hidden-state slice, 128 token lines of 128 bytes, then the weight slice, a line of 128 bytes a column | By the supply lane's copies |

The stages tile is the one run-time tile. A slot's lines are K-major under the 128-byte swizzle: a line is one token's, or
one column's, 64 elements of the hidden width. A tensor map's box is fixed and a swizzled box lands on a swizzle period of
eight lines, so a run of a tile's weights (its gains, its rows, its values) is copied in boxes of 8 << k lines, six maps a
weights tensor, and each run starts on a line that is a multiple of 8. The launch lists a tile's weight copies once, ten
at most, and the supply lane walks that list a stage; the lines a box reads past its run are columns the
solvers never read. The bias step's operands are plain K-major 16-byte lines, a step's last eight elements a block of zeros
both share.

## The stage graph

Each row is a level of work. Nothing waits on work its own role just issued.

| Work | Role | Waits on | In flight ahead of use | Its completion hands off |
| --- | --- | --- | --- | --- |
| A slot's tile copies | Supply lane | The slot's release | Every slot the issuer does not hold | The slot full, on the copies' bytes |
| A tile's bias lines: eight 4-byte global loads a lane, each split into three BF16 pieces, then eight 16-byte shared stores | Warp 9, every lane | The lines' release | A tile ahead of the bias step | The lines ready |
| A block's bias step of a tile | Issuer | The lines ready; the block's accumulator's release | None | After the second block's, the lines' release |
| A stage's steps, block by block | Issuer | The slot full | None: the supply is ahead | The stage's commits: the slot's release and the pace. A block's last step of a tile hands its accumulator over |
| The hand-over: the rows left in place and the values swept, then a block's held rows loaded | The block's four solver warps | The accumulator's hand-over | A sweep's next chunk; then all eleven loads of a thread's chunks, and one wait | The accumulator's release |
| A row left in place: its loads, its solve, its stores | The same warps | Its own loads | The next chunk's load | Nothing of its own |
| A share of the held rows: solve, quantize, stores | Solver warps | The pace of a stage | A chunk's logits on two to four chains; nothing on memory | Nothing: the pace is released before the share |
| The density's reductions | One lane a solver warp | The pace | One a pace | Nothing |

### The issuer's order

For a tile the issuer waits for its bias lines, then walks its stages. In the tile's first stage it takes each block in
turn: it waits for the block's accumulator to be released, issues the bias step, which overwrites the accumulator, and then
the stage's four steps. In every later stage it issues four steps a block. A stage ends with two commits, the slot's release
and the pace; before a pace's arrival the issuer waits for the solvers' release of the pace eight stages back, which a
solver gives as soon as it has seen that pace: a row's solve outlasts several stages, and the issuer runs on under it. A block's last
step of a tile is followed by a commit of its own, the accumulator's hand-over, so the first block's rows are being taken
while the second block's last steps run, and the next tile's first steps into the first block run while the second block's
rows are taken.

### A solver warp's order

Warp w holds lane quarter w mod 4 of block w div 4: a thread is a token. For each tile and each of its stages the warp
waits for the stage's pace, arrives on the pace's release, and solves its share of the rows it holds, which are the tile
before's: the rows are spread evenly over the tile's stages but the last, which takes what is left. After the tile's last stage it waits for its accumulator's hand-over. At a head's first hand-over the gain columns
come first: each thread forms its token's gains and holds them for the head. It then sweeps the rows left in place and the
values where they are, a chunk in flight ahead, issues the eleven loads of its chunks as one burst, waits once, masks the
tail of a held row that ends inside a chunk, and arrives on the accumulator's release. The held words of the tile before
are dead through the sweeps, so the sweeps' chunks and the held words never share the registers. The CTA's last group has
no stage after it and is solved in one run.

A thread's held words are eleven 16-word chunks, a row a run of whole chunks. Registers are not indexed at run time, so a
row's chunk is reached through ordered comparisons into the compiled segment of that chunk. One row program serves a held
row and a row in tensor memory: it takes its chunks from an accessor, the held chunk's segment or a 16-word load. A pass
over a row's chunks makes its scalar opaque inside the segment: the arithmetic of every chunk is invariant in the chunk
loop, and the compiler otherwise computes all of it ahead of the loop and keeps it.

A share solves its rows one after another. A row's sweeps are serial, each needing the threshold of the one before; within
a sweep a chunk's sixteen logits run on two to four chains.

### The supply warp's order

For each tile, warp 9 first writes the tile's bias lines: it waits for the lines' release, each lane loads its columns'
biases and stores them, every lane fences, and one lane arrives. Then, a stage at a time, its elected lane waits for the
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
| Bias lines ready, two | Warp 9's arrival after its lanes' fences | The issuer, before the tile's first bias step |
| Bias lines released | The commit after the second block's bias step | Warp 9 |
| An accumulator handed over, two | The commit after the block's last step of a tile | The block's four solver warps |
| An accumulator released | Four arrivals, a solver warp each after its loads have landed and its rows in place are stored | The issuer, before the block's next bias step |
| A pace ready, eight | The stage's commit | The eight solver warps |
| A pace released | Eight arrivals, a solver warp each once it has seen the pace | The issuer, eight stages on |

A stage's commits are two; a tile's first stage adds one, its last adds two.

The order of every wait and arrival is replayed outside the kernel under random interleavings, each tenant's contents
tagged, before a role's body changes it.

## Registers

The [spec](../../specs/kernels/producer/blackwell.md#registers) fixes each warpgroup's count.

| Role | Phase | Live registers a thread |
| --- | --- | --- |
| Solver | The hand-over | Two or three chunks of a sweep, then the held words loading, up to 176; the token's seventeen gains |
| Solver | A share | The held words; for each row in flight its max, its threshold and its sums; the gains |
| Solver | A row left in place | Two chunks of 16 words, a third where the row ends inside a chunk; the row's max, threshold and sums; the gains |
| Issuer | Every phase | The step's two descriptors and its accumulator's address; its facts of the call packed |
| Supply | Every phase | A copy's source and destination; a lane's eight bias words while it writes the lines |

## Components

Each component's line is stated here before its code: who executes it, how often, and what a trip issues.

| Component | Executes | A trip |
| --- | --- | --- |
| Supply, a slot | One elected lane of warp 9, once a stage | One wait for the slot's release, one arrival stating the slot's bytes, one tile copy a live block and one a box of each run of the weight slice |
| Supply, the bias lines | Warp 9's lanes, once a tile | One wait; eight 4-byte loads, their splits and eight 16-byte stores a lane; a fence; one arrival |
| Issuer, a stage | One elected lane of warp 8, once a stage | One wait for the slot; four step instructions a live block in a straight block; two commits and one wait for a pace's release. In a tile's first stage a wait and a bias step a block, and a commit; in its last a commit a block |
| Solver, the hand-over | Each solver warp, once a tile | One wait, eleven loads of 16 words, one wait, one arrival |
| Solver, a softmax row of w logits | Each solver warp, a row of its share | w / 2 for the max; a logit a multiply-add, an exponential, an add and a round; three a packed word of four digits; a reciprocal; w / 16 digit stores and a scale store: 88 at w = 16 |
| Solver, an entmax 1.5 row of w logits | The same | w / 2 for the max; six sweeps of four a logit, the sum of squares on four chains, each sweep closed by a reciprocal; four a logit to quantize; three a packed word; two a digit column for the ballot and one a logit for the live count; w / 16 digit stores, four mask stores a 16 columns, a scale store and the row's count kept for its reduction: 573 at w = 16 |
| Solver, a sparsemax row of w logits | The same | w / 2 for the max; eight sweeps of five a logit, each closed by a reciprocal; three a logit to quantize; the pack, the ballot, the count and the stores as entmax 1.5's: 801 at w = 16 |
| Solver, the values | Each solver warp, once a head | A load of 16 words, eight conversions to BF16 pairs and two 16-byte stores, a 16 channels |
| Solver, the density | One lane a solver warp, a pace | One integer reduction |
