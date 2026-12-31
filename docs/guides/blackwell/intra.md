# Blackwell intra layout and scheduling

The stage graph of the [Blackwell intra](../../specs/kernels/intra/blackwell.md): what each role does in its steady state, what
it waits on, what is in flight ahead of use and the registers that holds. The spec names the units used here: a read block, a
write tile, a tile pair, a read slice and a group of terms in hand. A tile pair is the steady-state window of every role.

## Launch decisions

The launch function decides these from the call's aligned widths, its G and the arm's stored width, and hands them to the
kernel as launch arguments. The kernel's layout and the launch read the same function.

| Decision | Rule |
| --- | --- |
| Slices a term | The sum over the levels of width / 32, a 16-digit level one |
| Room | The read slices tensor memory holds at the arm ([tensor memory](#tensor-memory)) |
| Terms in hand | As many as have all their slices in the room, at least one |
| Slices through the swap slots | None, but where one term's own exceed the room: then what it needs past the room less two |
| The first swapped slice | Its term, level and step in the group, which every tile pair starts bringing from |
| A write stage | 64 bytes a digit of the levels it holds: every level with several terms in hand, a pair of levels with one |
| A widened write stage | Twice that, in a call whose every level has 16 digits |
| Ring depth | The most tile pairs whose write stages and values stages fit shared memory, up to the eight the barriers are declared for |

A further group costs every tile pair its write tile's copies again and one more value group. A swapped slice costs every tile pair
a load, a store and a hand-off, and three are the fewest a group swaps: timed on a depth-four and a depth-three routing of four
terms, one more group is the faster.

A group runs every write tile of the read block before the next group starts. With one term in hand a tile pair takes one
write stage a pair of levels, so a depth-four call takes two and its write ring holds twice the stages of its values ring.

## Tensor memory

A lane is a read token of the read block in hand. Columns are 32-bit. A scale or drain warp loads and stores its own
lane quarter: its addresses carry the quarter's first lane, 32 times the warp's place among four, in their upper half
(`own_column`). The issuer's steps address lane 0 and span all 128.

An arm holds two sets of score tiles and one weight set where the slices of one term, every level at the arm's widest, fit
beside them, and one set and two weight sets otherwise. At 64 channels that is every arm but depth three and four at 256
digits.

| Tenant | First column, one set | First column, two sets | Columns | A lane's words |
| --- | ---: | ---: | ---: | --- |
| Score tiles, two a set | 0, 64 | 0, 64; 128, 192 | 64 each | Column c is the level's exact sum against write token c |
| Weight sets | 128, 160 | 256 | 32 each | Eight columns a value step: 16 write tokens as BF16 pairs |
| Accumulator | 192 | 288 | Stored width + 8 | A channel a column, then the mass and seven unused columns |
| Read slices | 200 + stored width | 296 + stored width | 8 each | The lane's 32 digits of one level of one term, in order, or a 16-digit level's 16 as BF16 where the call widens |

The room is 35, 31, 27 and 23 slices at stored widths 32, 64, 96 and 128, and 23, 19, 15 and 11 beside two sets of score tiles. Where a group passes slices through the swap
slots, the slots are the last two slices' columns.

## Shared memory

| Tile | Holds | Written |
| --- | --- | --- |
| Controls | Every barrier below and the tensor memory base | At entry |
| Stages | The two rings: a tile pair's write stages and its values stage, the ring depth of each; then, at the tile's end, one 16-digit block of zeros | By the supply lanes' copies; the ones and the zeros at entry |

The stages tile is the one run-time tile. Each write level starts on a 1,024-byte boundary.
The ring origin is rounded up to this boundary and the pitches of both rings and each level's size
are multiples of it. Rows of 32, 64 and 128 digits land in a panel swizzled at the row width. Rows
of 256 digits land in two consecutive 8,192-byte panels. Each panel's swizzle base offset is zero.

A 16-digit level takes a bulk copy of 64 lines of 16 bytes. When every level is this narrow,
the stage reserves twice the bytes and the widening warp writes eight BF16 digits per line into each
half. Beside wider levels a 16-digit step reads the zero block past the ring as its second half.

A values stage holds the write tile's 64 token lines of
each 64-channel slice, 128 bytes a line under the 128-byte swizzle, then 64 lines of BF16 ones, then its 64 write factors.
A value step reads its columns in blocks of 64, each one slice's distance past the last, so at stored widths 64 and 128
its mass columns are the ones one slice past its last slice of values. At 32 and 96 the mass columns are columns 32 to 39
of the last slice itself: the fifth 16-byte chunk of each token line, at its swizzled place (chunk 4 exclusive-or the
line's low three bits). The copy lands zeros there, so two scale warps, a lane a line, store ones once the stage is full
and fence them before the weights are handed over.

## The stage graph

Each row is a level of work. Nothing waits on work its own role just issued.

| Work | Role | Waits on | In flight ahead of use | Its completion hands off |
| --- | --- | --- | --- | --- |
| A write stage's coefficient copies | Supply lane, warp 13 | The stage's release | Every stage the consumer does not hold | The stage full, on the copies' bytes |
| A values stage's tensor-map copy and its factors' copy | Supply lane, warp 14 | The stage's release | The same | The tile pair's first write stage full, on its bytes and these copies' |
| A write stage's rows widened | The widening warp, warp 15 | The stage full | A token line's load behind the line before it | The stage widened |
| A group's read slices: global loads, then stores to tensor memory | Drain warps | The stores wait on the old slices' release; the loads wait on nothing | The loads run a batch of slices ahead of the stores; a group's first batch, and the later read block's, is loaded at the last tile pair of the group before and held in registers across the tick | The slices stored |
| A swapped slice | Drain warps | Its slot's release | Its loads issued once its slot is released, beside the pair's Grams on the resident slices; one slot filled while the other is stepped | The slot stored |
| A level's Gram steps | Issuer | Its write stage full or, where the call widens, widened, the score tiles released before its pair's first step, its slices stored | A tile pair ahead of the value group | After its pair's last step, the pair's commit; after a stage's last level, the stage's release; after a slot's or a group's last step, its release |
| A pair of levels' score loads | Scale warps | The pair's commit | Both in flight together, then converted, where they are integers, and multiplied while the next pair's steps run | Both score tiles' release, once the loads have landed |
| Merge, sum and round | Scale warps | Nothing more: the values landed before the tile pair's first Gram was issued | None: register arithmetic | Nothing |
| The weights' store | Scale warps | The weight set's release | None | The weights stored |
| A tile pair's value steps | Issuer | The weights stored; a read block's first group also the accumulator's release | None | The commit releases the weight set and the values stage; a read block's last also hands over the accumulator |
| The accumulator's load | Drain warps | The read block's last value commit | Every load of a thread's row, then one wait | The accumulator's release |
| The reductions | Drain warps | Nothing: the warp's own pace | One four-wide reduction a warp, then about a microsecond asleep, through the later read block; the CTA's last block at once | Nothing |

At exit all warps rendezvous after the reductions. The issuer releases tensor memory. Every thread
executes `ops::dependency_wait()` before returning from `intra_kernel`. This places the wait for carry
after all independent work. A CTA waiting here still occupies resources until it can exit.

### The issuer's order

For tile pair j of a group the issuer issues the Grams of pair j + 1, every term in hand level by level, and then the value
steps of pair j. The order runs on across a group's end and a read block's end: the next group's or block's first Grams
precede the last value steps of the one before. A level's first step overwrites its score tile and the rest accumulate; a
read block's first value step overwrites the accumulator. A pair's first level takes the first score tile and its second
the other, the pair one commit group. Tile pairs alternate between two weight sets.

A pair of levels' tiles are away for the round trip of a commit, the scale warps' load and their release, longer than the
pair's steps at narrow widths. With two sets of score tiles the pairs alternate between them, and one is stepped while the other
is loaded. At depth three and four a term's first pair takes one set and its second the other, a constant of the code; at depth
one and two a term's one pair and the next term's alternate. One weight set makes the room: weights are stored once a tile
pair, and the value steps that free the set are issued behind the next pair's Grams, before the scale warps are done with them.

The kernel is compiled for the call's depth and for the digits of its widest level (16 to 256), an arm each, so no role
tests the depth and a level issues that level's step instructions and no more, the ones past its own switched off by a
test of their own. At 16 the arm steps BF16, one step a level with no test, and holds no conversion; at any other width it
steps u8. No role tests the format. Whether a term has a slice past the resident ones is a test a term, which picks the plain body or the
one that takes the swap slots; inside a body no level tests it.

The launch records the step count, starting read slice, offset in the write stage and descriptor upper
word in `LevelPlan`. The upper word holds the stride of eight panel rows and the swizzle mode. The
issuer forms the low word at the first write stage and advances it by the ring index times the stage
pitch. For a 16-digit level beside a wider level, each line of advance also subtracts one from the
distance to the zero block.

For a swizzled panel the leading offset is one 16-byte line. K step s adds
`512 × floor(s / 4) + 2 × (s mod 4)` lines. Only width 256 reaches step four, where the offset
jumps from six lines to 512. Resident and swapped steps use the same calculation.

### A scale warp's order

Two warps share a lane quarter, each with 32 of the score tile's 64 columns. For each term in hand the thread's read
factor is loaded from global memory first, so the term's commits cover its latency. For each pair of levels: wait for the pair's
commit, issue both tiles' loads of 32 words a thread, wait for the loads and release both score tiles, then convert and
multiply while the next pair's steps run. The first two levels multiply into the term's weight, the last two into a second product that then
multiplies the first. After a term's last level the weight times the read factor is added into the terms' sum.
After the last term in hand, the scale warps fill the mass columns where needed and load the 32 write factors
from their half of the values stage. Every lane fences these shared memory accesses against the async proxy.
This orders the mass stores before the value steps and the factor loads before the supply lane refills the stage.
The warps multiply by the write factors, clear future entries on the read block's own two write tiles and round
to BF16 pairs. They wait for the weight set's release, store the weights and synchronize before the leader arrives.

### The widening warp

Warp 15 takes the write stages in the supply lane's order, one flat loop over the call's stages. A thread owns two token
lines of a level. A line's 16 bytes become eight BF16 digits in the line's own place and eight a digit block on, where no byte
landed, so no lane writes what another has yet to read and the warp needs no sync between its loads and its stores. A pair of
bytes becomes a pair of BF16 digits in one permute and one packed multiply by 2^127: a byte in a half's low bits is 2^-133
times itself, so the digit is its byte times 2^-6, exactly. The drain warps widen the read side the same way as they store it.
The launch multiplies the digits' unit by 2^12 a level.

### A drain warp's order

A lane loads a 32-byte slice at byte offset `row × width + 32 × step`. The row index includes the
batch and read plane, with physical token count as the plane pitch. The byte product is wide.
For 16 digits the lane loads 16 bytes and supplies zeros for the upper half or widens the bytes to BF16.
Two batches overlap in registers. A trip loads the next batch before storing the previous one.
A group's resident slices are
brought at its first tile pair; its swapped slices at every tile pair, each stored once its slot is released. The
first batch of a group, or of the later read block, is loaded a tile pair early: after a group's last tile pair has its
slices, the thread loads the next group's first batch and holds it, so the first stores wait on no
global load. The pass of the walk that ends at the later block's first tile pair brings nothing there, since the first
block's row is loaded next.

At a read block's end a drain thread
loads and reduces its token's mass, which frees those registers, then loads its row, waits once and releases the
accumulator. A block's row is loaded only after the next block's first tile pair has its slices, stored and swapped: the
issuer steps that pair's Grams before the block's last value steps, so a drain warp that waited for the hand-over first
would hold them.

A row and the slice loop's state are never live together, since both would not fit a drain thread's registers: the walk
runs as two passes, through the later block's first tile pair and after it, and the first block's row is loaded between
them. Where the later block brings no slice after its first tile pair (no swapped slice and one group), that row is
reduced one four-wide reduction and then about a microsecond asleep, so no run of reductions forms; before each one the
warp tests, without waiting, whether the later block's last value group has committed, and reduces what is left at once
if it has. Otherwise
it is reduced at once, before the later block's other slices. The CTA's last row is reduced at once.

A reduction's address is its channel group's fixed place in the row. A row reduced at once is one straight block of
reductions, its length the call's value width: one case of a uniform switch over the four widths a stored width serves,
so a channel group past the value width is never added. A lane past the window's tokens is not guarded: it adds zeros
inside a live row. A reduction's address formed from a run-time select, 32 of them beside a 128-word row, does not fit.

The order of every wait and arrival is replayed outside the kernel under random interleavings, each tenant's contents
tagged, before a role's body changes it.

A group's rows are asked into the L2 a group ahead: at a group's first tile pair one thread issues a bulk prefetch a level a
term of the next group, or of the later read block's first, since the loads at a group's start are what the issuer waits on.

### A supply lane's order

An elected lane waits for each stage's release and states the total bytes expected before issuing its
copies. Each write level contributes 64 times its digit width in bytes, including both panels at width
256. The level's tensor map has dimensions `(width, batch × write heads × tokens, 1)` and box
`(min(width, 128), 64, 1)`. Both panels use that map at digit coordinates 0 and 128 with global
row stride 256. The value lane issues one tensor-map copy per 64-channel slice and one bulk copy
of the factors. These contribute to the first write stage's barrier as before.

## Hand-offs

The walk assigns a read block, term group and write tile to each visit. Those determine the work even
when the rings wrap. The four lane quarters and two column halves have disjoint portions of each score
and weight tile. All eight scale warps participate in every transfer of that tile. A single issuer
accumulates the read block, so there is no turn between competing issuers.

The [shared resource cursors](../pipelining.md#sharing-a-resource) track physical uses. The write ring
advances once per write stage and the values ring once per tile pair. Their depths are fixed for the
call. The values lane also tracks the first write stage of each tile pair because both copies signal
that stage. Fixed-depth stages use the ordinal of the level pair for scores, the tile pair for
weights and the actual swapped slice for swap slots. The group and block count uses of the resident
slices and accumulator respectively. A short group advances only the stages it uses.

The controls tile holds detached credits because the operands occupy separate shared and tensor
memory ranges. The hand-off table assigns the barrier indices and arrival counts. A producer reserves
storage on the preceding free phase and a reader waits on the current ready phase. A copy completes
on its transaction barrier. Tensor operations signal by hardware commit. A warp publishing tensor
stores or widened rows waits for the required completion, fences its accesses and joins before its
leader signals readiness. The last reader returns the credit, including the last hardware read.
The write and values rings have separate release events even when their copies share a ready event.

These credits cover one CTA. The drain releases the accumulator after register capture and can
continue reducing those registers into the global planes. The dependent launch wait at kernel exit
orders completion with carry. The caller keeps both planes live for readout.

| Barrier | Completes on | Waited on by |
| --- | --- | --- |
| A write stage full, one a stage of the ring: its depth times the stages a tile pair takes | The lane's arrival and its copies' bytes; a tile pair's first write stage also the values lane's arrival and its copies' bytes | The issuer, before the stage's first Gram, or the widening warp |
| A write stage widened, one a stage of the ring, where the call widens | The widening warp's arrival after its stores are fenced | The issuer, in place of the stage full |
| A write stage released | The commit after the last Gram step that reads it | Supply lane, warp 13 |
| A values stage released | The value group's commit | Supply lane, warp 14 |
| A set of score tiles ready, one or two | A pair of levels' commit | The eight scale warps |
| A set of score tiles released | Eight arrivals, a scale warp each after its two loads have landed | The issuer, before a pair's first step |
| A weight set stored, two or one | Eight arrivals, one per scale warp after its factor reads and mass stores are fenced and its weight store has landed | The issuer, before the value steps |
| A weight set released | The value group's commit | The scale warps, before their store |
| The slices stored | Four arrivals, a drain warp each | The issuer, before the group's first Gram |
| The slices released | The commit after the group's last Gram step | The drain warps, before their stores |
| A swap slot stored, released, two | As the slices', a tile pair at a time | As the slices' |
| The accumulator handed over | The commit after a read block's last value step | The drain warps |
| The accumulator released | Four arrivals, a drain warp each after its loads have landed | The issuer, before the next read block's first value step |

A tile pair's commits are one a pair of levels a term in hand, one a write stage and two a value group; a slot adds one a tile pair,
a group one and a read block one.

## Registers

The [spec](../../specs/kernels/intra/blackwell.md#registers) fixes each warpgroup's count.

| Role | Phase | Live registers a thread |
| --- | --- | --- |
| Scale | A level's load in flight | 32 loading, 32 of the term's weight, 32 of its second pair's product at depth three and four, 32 sums, the term's read factor |
| Scale | Rounding and store | 32 sums becoming 16 packed words |
| Drain | Bringing slices | Two batches of slices, nine words a slice: one a 32 channels of the stored width in each batch |
| Drain | Draining | The mass's eight words, reduced before the row is loaded; then the row, the stored width |
| Issuer | Every phase | The step's two descriptors and addresses; its facts of the call packed |
| Supply | Every phase | A copy's source and destination |
| Widening | Every phase | A line loading, a line's four words and their eight as BF16 pairs |

The write factors are read from shared memory where they are multiplied, four at a time, and are not held.

Four things the compiled arms showed. A value defined on only some paths leaves the registers for local memory, so an
empty slot of a batch is zeroed. A held row and the slice code together do not fit a drain thread, so they are never
live together. The drain's count is the least at which no arm keeps a stack frame. The fourth: a value formed at entry and used
in every role has one home for the whole kernel, which the last warpgroup's 32 registers at stored width 128 do not hold, so
each warpgroup forms the walk itself after it takes its registers.

## Components

Each component's line is stated here before its code: who executes it, how often, and what a trip issues.

| Component | Executes | A trip |
| --- | --- | --- |
| Supply, write lane | One elected lane of warp 13, once a write stage | One wait for the stage's release, one arrival stating the stage's bytes, one bulk copy at width 16 or one tensor copy per panel at larger widths |
| Issuer, a level's Gram | One elected lane of warp 12, once a level a term a tile pair | At a pair's first level one wait for the score tiles' release, then the arm's step instructions in a straight block, each live where the level has that slice resident; a swapped slice's step alone behind its slot's wait, with its slot's commit; one commit after a pair's last level |
| Issuer, a tile pair's values | The same lane, once a tile pair a group | Waits for the weights and, first in a read block, the accumulator; four step instructions; two commits, and a third at a read block's end |
| Widening | Warp 15, once a write stage where the call widens | One wait for the stage full; two 16-byte loads, 16 permutes, 16 packed multiplies and four 16-byte stores a level; a fence, an arrival |
| Scale, a pair of levels | Eight warps, once a pair of levels a term a tile pair | One wait, one fence, two loads of 32 words, one wait for them, one arrival; 32 multiplies and, in an arm that steps u8, 64 conversions |
| Scale, a tile pair | Eight warps, once a tile pair a group | A global load a term; 32 multiply-adds a term; eight 16-byte shared loads of the write factors and 32 multiplies; 32 selects on the two diagonal tile pairs; 16 packs; one store of 16 words, its wait, a fence, an arrival |
| Drain, slices | Four warps, once a group, and once a tile pair for swapped slices | One 32-byte global load (16 bytes at width 16) and one store of eight words per slice per thread |
| Drain, a read block | Four warps, once a read block | One load of eight words and a reduction for the mass; a load of 32 words a 32 channels; one four-wide reduction a four channels of the value width |
| Supply, values lane | One elected lane of warp 14, once a tile pair | One wait, one arrival stating the bytes, one tensor-map copy a 64-channel slice (8,192 bytes, zeros past the value width) and one bulk copy of the tile's 256 bytes of write factors |

The values' tensor map views the caller's values as value width by write heads by batch times tokens, in boxes of 64
channels of one head over 64 tokens, so a box is one slice of a write tile and nothing past the value width is read.
A copy's source row is formed in 32 bits and widened once by the level's bytes.
