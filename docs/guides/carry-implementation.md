# The carry as built

How the carry's code does what its specs ask, at the level of instructions: the loads, the tables, the registers, the
schedules. The design is the specs' -- [carry](../specs/kernels/carry.md), [readout](../specs/kernels/carry-readout.md),
[supply](../specs/kernels/carry-supply.md), [execution tile](../specs/kernels/carry-execution-tile.md),
[carve](../specs/kernels/carry-carve.md) -- and everything on this page is a free axis under it, taken by measurement: a
change to any of it that keeps the specs is a change to the code and to this page, never to a spec. The code is
`csrc/fsla/src/carry/carry_kernel.cuh`; its comments name each piece where it is built.

## Registers

<a id="registers"></a>THE LINES, a thread's registers a role (the split, [launch shape](../specs/kernels/carry.md#register-split)): the
same at both channel shares, since at 32 channels the readout's sums are half as many and a fold's den's twice, its blocks', and the
readout's line is its set-up's and its factors' at three and four levels. A phase's peak live is held against its role's line
([registers](registers.md)):

- A FOLD holds the box's state for the call (128 accumulators, and the den's: its step's 4 a block at the 64-channel share, 16,
  and a row's sum's 2 a block at 32, 16), two A fragments (8), its own places for the call (4: its line of a step's batch load,
  its two tokens' lines, where it puts their factors and where it loads its step's four), its two rows' leaf bits (2), the slot's
  control (about 12) and the expansion's temporaries. Its ENTRY loads and its EXIT stores A LEAF ROW A BLOCK OF ITS OWN -- a
  thread's own fragment of the row straight between the state's plane and its accumulators, a loop of one trip the compiler
  cannot see through, so a row's words are accumulators (or stored) before the next row's are formed
  ([a block bounds the schedule](ilp.md#a-block-bounds-the-schedule)) -- a row's two plane addresses its only ones, and the
  call's and the warp's facts the warp's across both. Where the state is under the folds' accumulators' leaves (a box of 256
  leaves, a fold tile under a block's 64) the blocks and rows it does not fill load, step and store nothing.
- THE READOUT holds its two readers' sums (32 or 16) and their den step's 4, two operand buffers (8), its line's mask, a
  K-step's two loaded words, two factors and eight products, the next K-step's row and then its loaded words and factors, and its
  own places for the call (its line of a batch load, where it puts a factor and loads its pair); the tile's shape, the ring's
  places, the call's output line and the warp's place among the readout's four are the warp's.
- THE SUPPLY holds its ring's counts and words, its form's step a constant (a uniform switch on the folds' share) and the
  batch's products formed at a slot's close.

No shipped arm keeps a spill or a stack frame (`//:ratchet_gate_gaps`' `shipped_arm_keeps_local_memory`); an arm that cannot is
declared beside the kernel with the phase that passes its line (its `kernel_checks`' allowances, `csrc/fsla/src/carry/BUILD.bazel`).

## The fold

<a id="fold-slot"></a>A FOLD'S SLOT, ITS GRAPH: the slot landed (its full edge); its word read, one load, its facts one value the warp
shares (its tile both ways, its steps -- its listed tokens' sixteens --, whether it ends the window); a block of the slot's tile
placed BY ONE LOAD of its row of the warp's BLOCKS' TABLE -- where, in a slot of the block's tile, the warp's rows' lines are, the
batch level's and each other level's, written once a call by the warp's lanes, a lane a block; the ring's places (its first slot
and edges, a slot's size, its word's and scales' places) are the warp's for the call, so a slot derives nothing from the call's
facts; THE BLOCK'S TOKENS' FACTORS, formed once a (slot, block) by the warp's lanes, tokens l and l + 32 in lane l -- their
scales, token-major, one load per token, and a byte a token a level the warp's rows share --
and put in the warp's table ([expansion](#expansion)); a step's loads -- its rows' bytes on the batch level, ONE BATCH LOAD the
warp ([batch loads](../rules/kernels/batch-loads.md)), and its four tokens' factors, one load --; its products and packed words;
the step issued, and beside it THE DEN'S STEP, the same words on a block of ones (at the 32-channel share the rows' sums of the
step's rounded words, under the step: [den](#den)); the block's stage closed (a step left open across the blocks' branches or the
slots' loop is one the assembler serializes); the slot released behind its last step. A step past the slot's tokens is not
issued. Two steps of a block are in flight, their operand words two buffers; nothing of the next slot is staged ahead: its
loads' registers are not the fold's to hold at its line. A short step is padded on the coefficient side, a zero byte, never by
zero value lines.

<a id="fold-rows"></a>A FOLD WARP'S ROWS RUN ALONG ONE LEVEL, its tile's BATCH LEVEL
([execution tile](../specs/kernels/carry-execution-tile.md#batch-level)): a warp's 16 rows of a block are 16 digits of it -- a line
of a token's bytes -- and every other level's digit is one a warp. A thread's two rows are the two digits its step's batch load
hands it, `2 (lane / 4)` and the next of the line, so the transposed load's word a pair of tokens holds its four coefficients'
bytes; a tile's place counts the batch level's digits lowest, the other levels' above them. A thread whose rows are no leaf of its
tile (a tile under a block's 64 leaves) holds no state.

<a id="publish"></a>THE IMAGE'S PUBLISH, a fold warp at a window's start, behind the image's read edge: each block of its accumulators
it fills narrowed to bf16, a pack a channel pair, and stored by MATRIX STORES, four matrices a store (its accumulator rows 0-7 and
8-15 by two 8-channel pieces: four stores a block at the 64-channel share, two at 32), a lane the address of an accumulator row's
piece, and the block's den by one store of two matrices more; the stores fenced and the image's ready edge arrived. Two stores are a
block of the schedule, so eight packed words are the publish's registers at the fold's line. A leaf's place in the image is its
block's plus its accumulator row's, so a fold warp keeps a small table written once a call, a block's place and each of its 16
accumulator rows', and a publish forms no place. A row that is no leaf of its tile is stored at a place of its own past the box's
leaves.

## The expansion

<a id="expansion"></a>Both sides pack the fp32 factors to bf16 before multiplying by the exact batch bytes.
For each byte x the upper byte 0x43 makes a bf16 value of 128+x for x below 128 and 2x otherwise.
A sign-replicating permute and a mask keep the low seven bits only for bytes at least 128. Giving these
residues the same upper byte yields 128 or x respectively. Packed subtraction gives x exactly.
Placing the bias first in the permute keeps the selectors immediate. Fold pairs bytes 0/2 and 1/3 across
tokens. Readout pairs 0/1 and 2/3 across digits and broadcasts the appropriate half of the factor pair.

A token's factor, for a warp's rows of a block, is its scales'
product times the digits' unit times its bytes on the levels the warp's rows share -- two multiplied as integers (under 2^16, so
`2^23 +` them is one float's bits) and taken by one fused multiply-add, a third multiplied in as a float. THE FACTORS ARE FORMED
ONCE A (SLOT, BLOCK) AND PASS THROUGH SHARED MEMORY: lane l forms the factors of tokens l and l + 32, so the warp's 32 lanes form the slot's 64
in one pass, and stores them in its warp's table in the order a step's thread loads its four in one load. A factor is no
coefficient. A thread whose rows are no leaf of its tile loads its factors from a table of zeros, so its words are zeros with no
mask and no branch. A reader's factor is the digits' unit times its bytes on the levels other than its tile's batch level, the reader
factor left out ([scales](../specs/kernels/carry-readout.md#scales)). This is the arithmetic the oracle's rule counts
([oracle's rule](../specs/kernels/carry.md#oracle-rule)): a change to it re-derives the rule.

<a id="den"></a>THE DEN AS BUILT: at the 64-channel share a tensor step beside each value step, 64 leaves by 8 columns by 16 tokens,
the same A words on a constant block of ones in shared memory: four accumulators a block a thread, a row's den its first column. At
the 32-channel share, whose eight blocks' sixteen more accumulators pass the fold's register line (the assembler serializes the
steps), each fold thread sums its A fragment's bf16-rounded coefficients, reduced across the threads sharing a row. A row's den
piece in the image is the den step's 8 columns: the den step's accumulators stored as they are at the 64-channel share (a row's den
its first column, the other columns the step's sums without the entry's mass, which no reader takes), at 32 a row's sum of its four
lanes' in every column.

## The image

<a id="image-layout"></a>THE IMAGE'S LAYOUT ([the spec](../specs/kernels/carry.md#image-layout)). ITS READER is a readout step, B through
the step's descriptor in the unswizzled rows form: a RUN is a step's 16 rows, a row a leaf's channels of the share in bf16, an
8-channel piece a 16-byte line, a piece's 8 rows 8 lines running, a row's pieces 128 bytes apart, rows 8-15 after rows 0-7 at
the descriptor's stride. A row's last piece is its den's, the den step's 8 columns ([den](#den)), read by the readout's den step at
the run's same strides. A leaf's place is its read tile among the box's, then its place in the tile with the read tile's batch
level's digits lowest; a run is 16 places, and in its run a place's row is the K column the readout's batch load hands its digit --
a reader's line's byte `4 t + j` is the step's column `2 t + (j & 1) + 8 (j >> 1)`. ITS WRITERS are the folds' matrix stores, each 8
accumulator rows' one piece: 8 lines, which are one wavefront where they are 8 bank groups and as many wavefronts as rows share a
group otherwise. Those 8 rows are the even or the odd digits of a fold warp's line on the FOLD'S batch level, so they differ in that
digit's bits 1 to 3 alone. So (1) rows 8-15 start ONE LINE past rows 0-7's pieces, and (2) a run is SKEWED by those three bits where
they lie above a run in the image's order (the two sides' batch levels differ), up to 7 lines, a run's bytes holding its skew's
room. Where the bits lie inside a run (the two batch levels are one) the rows' own columns and (1) make the 8 groups; where they lie
above it, the skew does. THE ACCESS TABLE: a fold's matrix store, 32 lanes, 4 matrices, each 8 rows of 16 bytes on 8 bank groups, 4
wavefronts a store, 512 bytes; its den's store, 2 matrices the same way, 2 wavefronts, 256 bytes; the readout's steps read it
through the tensor pipe's descriptor, no shared-memory port's wavefront.

## Shared memory

<a id="shared-memory"></a>THE TENANTS, each a named tile ([the spec](../specs/kernels/carry.md#shared-memory)), the rings' slots taking
the remainder, a ring as many as fit up to its barriers' sixteen (`kMostDepth`):

| tenant | writer | reader | size |
|---|---|---|---|
| the barriers | the entry | every role | a full and an empty edge a slot, a posted edge a fold ring's slot, and the image's ready and read edges |
| the image | the folds | the readout | a run a 16 leaves of the leaf budget at the channel share ([layout](#image-layout)): its den's piece in each row: 32 runs of 2,432 bytes at the 64-channel share (77,824), 64 of 1,408 at 32 (90,112), and a guard each side (a narrow read tile's steps read past its run: [readout](#readout-slot)) |
| the image's places | a fold warp, once a call | the same warp | a table a fold warp, a block's place and its 16 accumulator rows' ([publish](#publish)): 768 bytes |
| the readout's places | the first readout warp at setup | all four readout warps | 136 run offsets of 2 bytes, 64 tile entries of 8 bytes, shape, ring, output and call facts, 864 bytes total |
| the readers' factors | a readout warp | the same warp | four combinations of 16 fp32 factors per warp, 1,024 bytes total |
| the rings' tables | one warp at the entry | the supply | a row a tile of a ring |
| the folds' factors | a fold warp | the same warp | a table a fold warp, its slot's 64 tokens' factors in fp32 ([expansion](#expansion)), and a table of zeros: 2,304 bytes |
| the folds' blocks | a fold warp, once a call | the same warp | a table a fold warp, a 16-byte row a block of its accumulators ([fold](#fold-slot)): 1,024 bytes |
| the folds' leaves | a fold warp, at its head | the same warp, at its entry and its exit | a table a fold warp, a block's first leaf and each lane's two rows' leaves, so nothing of them is held across the slots ([registers](registers.md)): 288 bytes a warp, 2,304 |
| the den's ones | the entry | the folds' den steps | a block of bf16 ones, the den step's B ([den](#den)): 512 bytes |
| the token lists | the supply | the supply, the readout | one a ring ([token list](#token-list)): 64 regions of a slot's tokens, 2 bytes a token -- fixed by what may be listed and not released: a ring's sixteen slots, a tile's held region and a batch's two units' window of tokens and started region each, to a power of two --, a word a region, and a line of dead places, a word a lane ([the list's stores](#list-stores)) |

## The readout

<a id="readout-slot"></a>THE READOUT'S SLOT, ITS GRAPH, its four warps together (a warp 16 of the slot's 64 readers, a thread
two of them): the window's image waited (its ready edge), once a window; the slot landed (its full edge); its word read, one
load, its facts one value the warp shares (its count, its tile, whether it ends the window); THE TILE PLACED BY ONE LOAD of its
row of the warp's PLACES -- where its first run is in the image, and its first digit's low bits a level -- written once a call;
A K-STEP IS 16 LEAVES ALONG THE READ TILE'S BATCH LEVEL, a line of a reader's bytes, and every other level's digit one a
K-step: a COMBINATION of the other levels' digits is the K-steps of the batch level's lines (one, or one a 16 digits). The first four
run offsets arrive in one 64-bit load. Each descriptor adds a 16-bit run offset to the tile base.

At depth two, a single pass of eight steps has one, two or four combinations. Each combination therefore covers at
least two whole batch lines. The other digit range is aligned to its length, so it fits one aligned four-byte word.
A lane loads two words, one for each reader. Each quad broadcasts one word, and the eight quads access eight distinct
banks at a stride of four banks. Shifting away the leading digits makes the selected byte index the step index shifted
by the number of line bits. One pair of rounded factors serves two adjacent steps. The supply zero-fills the padded rows.
This path needs neither a mask nor a shared factor exchange.

Other slots form up to four combinations per pass. Each half warp forms the factors of 16 readers for one combination
and a second combination two places later when needed. A lane loads its pair of factors together. Up to four steps
form a chunk. Each step preloads the next matrix fragment and, on the general path, the next pair of factors. The general schedule alternates two
A fragments. The eight-step path preloads the next pair of lines while expanding the current pair, with two
groups of two A fragments in flight. Each pair shares a fence and commit. A wait for one group protects reuse.
The straight eight steps drain once, and a rolled chunk drains before its back edge.

The last steps overlap the two token loads, release of the slot and acquisition of the next slot's metadata when
the window continues. The final drain frees the image for publication on the last slot. Each warp adds the sums
directly from the accumulator fragment, with one live guard per reader surrounding its channel groups. Full spans for two live rows issue together without
per-group guards. For the den in slice zero, lane zero of each quad adds the first row and lane one takes
the second row from lane zero with a shuffle. The two remaining lanes issue no scalar reduction. No previous slot's sums survive the loop edge.

A NARROW TILE -- under 16 digits of its batch level -- is the same form: its line's bytes outside the tile are a neighbouring
tile's, so each thread masks its loaded words to the tile's bytes, its mask formed a slot (an AND a word a K-step), and the
step's run starts where the tile's digits' columns fall, reading rows outside its run under zero coefficients (the image is
zeroed at the CTA's start, with a guard each side).

## The steps

<a id="steps"></a>A FOLD STEP is the tile's 64 leaves (M) by `d_v` channels (N) by 16 tokens (K), and its den step the same 64 leaves
by 8 columns; a READOUT STEP is 64 readers by 16 leaves with the channels
and eight den columns together on N, 72 or 40 columns.

## The supply

<a id="supply"></a>THE RANGE WORDS of a (tile, read head) are loaded into the supply warp's registers a batch ahead of its list. TWO
UNITS ARE A BATCH (`kBatch`): a level of a batch's work (the words' AND, the lanes' running counts, the tokens' stores) is one loop
across its units. A slot's word carries its listed count, the pads' places in the slot zero bytes. A tile's last slot is held until
a later tile lists a token or the window ends, so its word can say it ends the window, and a window in which no tile has a live
token ends in one empty slot. A write slot's scales are TOKEN-MAJOR -- a token's levels' scales side by side, 4, 8 or 16 bytes a
token -- so a fold lane reads its two tokens' in wide loads. What a supply warp holds for the call is its side's tile's bits a level
and its batch-head, packed, its slot's parts and its places; a level's rows and scales at a window, its sizes and the planes under
its tile are formed from them at a slot's close.

<a id="token-list"></a>THE TOKEN LIST is REGIONS of a slot's tokens, 2 bytes a token, in the order the ring closes its slots, a tile's
first token of a window starting a region, and a region has a word -- its count, whether it is its tile's last, its tile -- written
where its tokens are listed and read where its slot is closed; a ring's slots and its regions go round in step, so a slot's taker
finds its tokens by counting its slots. A batch's units are listed, then every slot they make closable is closed: the regions before
the open tile's last, and at the window's end every region.

<a id="list-stores"></a>THE LIST'S STORES: each lane stores a token of its mask word at the token's rank, taken from the word's top, a
trip four tokens of each of the batch's units, so at worst 16 lanes meet on a bank. A lane with no token left in a trip stores to its
own dead place in the token list, a word a lane, so no list store is predicated: a predicated store compiles to a branch and a join.

<a id="value-lines"></a>THE VALUE LINES: a lane a 16-byte piece (8 lanes a line at a 64-channel share, 4 at 32); a line lands whole, a
row of the slot in the order the step's swizzle reads (128-byte at 64 channels, 64-byte at 32: a piece turns by its row's address, so
a write slot is whole 8-row groups of its value lines and the slots start on one).

## The work function

<a id="work-function"></a>THE CARVE'S WORK FUNCTION AS BUILT ([cost model](../specs/kernels/carry-carve.md#cost-model)): a price is
linear in its usage, so the compiler prices one unit of each usage with warpline's own function (a `constexpr` evaluation) and the
search, which prices thousands of tiles on the device, scales the units by the counts; the host's call floor calls `price` itself. A
copy's landing is a shared port byte (`cp.async.cg`, `cp.async.ca`: the carry issues no `ld.global.cg`), the output's channels
`red.global.add.v2.f32` bytes and a reader's den `red.global.add.f32` bytes; a table below the smallest L2 footprint the card measured
is priced by warpline's pricing, which holds it at the smallest row's. The planning launch's table is one double a stream an entry: a
tile's share is its levels' factors multiplied and a key without a sum has its side's whole binomial, so neither is stored, and the
codes the table admits stay where seven doubles an entry put them. The search prices every pair of a box's fold and readout tiles
at once, a thread a pair. The channel share's slices are the grid's x, a head's boxes of slice 0 then of slice 1 (a shift and a mask
at the entry), and the slice index is a uniform switch on what only slice 0 does: the folds' den, its image plane, the readout's den
step and add, the state's mass.

## Instruction counts and stamps

<a id="instruction-counts"></a>THE INSTRUCTION COUNTS are each component's SASS instructions in each arm's kernel by warpline's classes,
read from the shipped build, and who runs each line how often ([floors](floors.md#how-work-becomes-a-floor)).

<a id="stamps"></a>THE STAMPS ([the spec](../specs/kernels/carry.md#the-stamps)): a stamped warp holds warpline's cursor over its row of
`kStampCap` entries past warpline's head, and stamps the call's middle `kStampedWindows` windows; a mark the row has no room for is
counted and not stored. The sites, names, barriers and roles are `csrc/fsla/src/carry/carry_stamps.cuh`'s.
