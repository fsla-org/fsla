---
id: kernels/carry-readout
spec: The fold steps the coefficients as register A on the values as B; the readout steps the readers' coefficients as register A on the published image as B and adds its sums from registers on the fp32 output line.
applies-to:
  - "csrc/fsla/src/carry/**"
---
## What

<a id="fold-operands"></a>THE FOLD'S OPERANDS: the coefficients are register A, the tile's leaves on M, expanded in the issuing warpgroup's own
registers and double-buffered; the values are B, read from shared memory through the step's descriptor, the channels on N;
the window's tokens are the K of both. A short step is padded on the coefficient side, a zero byte, never by zero value
lines. A coefficient is a token's bytes on the tile's digits multiplied out by its rows' scales and the digits' unit
([expansion](carry.md#expansion-form)) and rounded to bf16.

<a id="readout-operands"></a>THE READOUT'S OPERANDS: the image is B, the state the folds publish, in shared memory by descriptor; the readers'
coefficients are register A, the readers on M, expanded in the readout warpgroup's registers, every reader byte multiplied
into its coefficients. <a id="image-either-carve"></a>The state reaches the readout through the image, stored once a window, whether the two sides'
carves differ or are equal; the image is never ringed (a snapshot at the window's top).

<a id="scales"></a>THE SCALES: a write row's bytes are multiplied by the row's fp32 scale where its coefficient is formed. A read row's are
not: the readout's sums leave the reader factor out ([operands](../interface/operands.md#reader-factor)), a read
coefficient being its bytes times the digits' unit alone, and a reader at or past the slot's count (a pad the supply
lists) zero; the supply copies no read scale. The per-token scale is never moved onto the values: the supply lays them tensor-ready and the step reads them as they
land, where a scale on them would cost a shared-memory round trip. <a id="den"></a>THE DEN:
at the 64-channel share a tensor step beside each value step, 64 leaves by 8 columns by 16 tokens, the same A words on a
constant block of ones in shared memory, so it sums the same bf16-rounded coefficients the value step uses: four accumulators a
block a thread, a row's den its first column. At the 32-channel share, whose eight blocks' sixteen more accumulators pass the
fold's register line (the assembler serializes the steps), each fold thread sums its A fragment's bf16-rounded coefficients,
reduced across the threads sharing a row. Either is one form at every depth. THE DEN REACHES THE READOUT IN THE IMAGE: a row's last piece is its den, bf16, the den step's 8
columns -- the den step's accumulators stored as they are at the 64-channel share (a row's den its first column, the other
columns the step's sums without the entry's mass, which no reader takes), at 32 a row's sum of its four lanes' in every column
-- published with the row ([layout](carry.md#image-layout)). A head in slices loads and stores it in slice 0 alone
([channel share](carry-carve.md#channel-share)).

<a id="readout-graph"></a>THE READOUT'S SLOT, ITS GRAPH, its four warps together (a warp 16 of the slot's 64 readers, a thread
two of them): the window's image waited (its READY edge), once a window; the slot landed (its full edge); its word read, one
load, its facts one value the warp shares (its count, its tile, whether it ends the window); THE TILE PLACED BY ONE LOAD of its
row of the warp's PLACES -- where its first run is in the image, and its first digit's low bits a level -- written once a call;
A K-STEP IS 16 LEAVES ALONG THE READ TILE'S BATCH LEVEL, a line of a reader's bytes, and every other level's digit one a
K-step: a COMBINATION of the other levels' digits is the K-steps of the batch level's lines (one, or one a 16 digits). THE
READERS' FACTORS, formed a PASS of two combinations by the warp's lanes, a lane a reader -- the digits' unit times its bytes on
the other levels at the combination's digits ([expansion](carry.md#expansion-form)), zero at or past the slot's count -- and put
in the warp's table, a thread loading its two readers' in one load; the pass's K-steps in CHUNKS of four, a straight block:
a K-step's loads -- its row of the warp's places, then by that row its readers' lines on the batch level, ONE BATCH LOAD the warp
([batch loads](../../rules/kernels/batch-loads.md)), and its pair's factors, EACH ISSUED A K-STEP AHEAD of its use: the row ahead of the
products of the K-step before, the line and the factors behind those products and ahead of that K-step's step --, its eight products and four packed words, the
step issued on the image's run at the K-step's place (the tile's place and the K-step's, its row's word and an add), ONE STEP
of the share's columns and THE DEN'S PIECE beside them (72 columns at the 64-channel share, 40 at 32: the run's den piece is the
step's last 8 columns at the run's own strides); two K-steps in flight, their operand words two buffers; a chunk's stage closed at
its end (a step is never open across a rolled loop's edge) BUT THE SLOT'S LAST CHUNK'S, open under the next slot's head and drained
behind it, its words held to the wait. The slot's first K-step sets the sums and the others add to them. TWO SLOTS IN FLIGHT: the slot's tokens
loaded and THE SLOT RELEASED behind its last K-step's loads (the steps read their words from registers and the image), THE NEXT
SLOT'S HEAD TAKEN UNDER ITS STEPS -- the next slot waited, its word, its facts, its tile placed and its mask --, then its steps
drained, the image released (its READ edge) where it ends the window, and ITS SUMS ADDED from registers
([adds](#output-adds)). A slot of no reader issues no step.

A NARROW TILE -- under 16 digits of its batch level -- is the same form: its line's bytes outside the tile are a neighbouring
tile's, so each thread masks its loaded words to the tile's bytes, its mask formed a slot (an AND a word a K-step), and the
step's run starts where the tile's digits' columns fall, reading rows outside its run under zero coefficients (the image is
zeroed at the CTA's start, with a guard each side).

THE READOUT'S REGISTERS, a thread's peak against its line (80 at either share): its two readers' sums and their den piece
(36 or 20), two operand buffers (8), a slot's head (its facts, its slot, its tile's place and its mask) and the next slot's while
the steps drain, its two readers' tokens, its line's mask, a K-step's two loaded words, two factors and
eight products, the next K-step's row and then its loaded words and factors, and its own places for the call (its line of a batch load, where it puts a factor and loads its pair); the
tile's shape, the ring's places, the call's output line and the warp's place among the readout's four are the warp's.

<a id="output-adds"></a>THE OUTPUT'S ADDS are issued by the readout: its warps add their sums straight from registers at the readers' output lines,
each warp owning whole channel spans so an add is a full 32-byte sector, by the widest vector reduction the span allows
(`red.global.add.v2.f32` for a lane's two contiguous channels); no panel and no drain ring. A row's den is its den piece's first
column (at the 64-channel share the other columns are a carried call's sums without the entry's mass), which the first lane of four
holds for both its rows: one reduction a warp adds them, the first lane its first row's, the second its second row's taken from the
first by a shuffle, the other two a zero (a predicated reduction compiles to a branch and a join). The lines are at the
caller's stride `d_v` and an 8-channel group past it is not added (a CTA-uniform bound a group,
[true d_v](../interface/two-contracts.md#true-d-v)). The output's line across CTAs
is fp32, and the intra adds into the same plane. The adds leave the multiprocessor by its global-memory queue for the L2's reduction units, each 128 bytes costing it the card's `global.reduce` cycles of `red.global.add.v2.f32` (`rows` `own` where the lines are the CTA's, `spread` where every CTA's share them). THE FINISH sums `num` and `den` in fp32 and divides and writes `y` once,
in bf16.

## Why

Blake (2026-11-29), asked "is it coefficients as register A, leaves on M, with values on B?": "yes"; "thats why i am
saying we change readout to have image on B."; on the adds, "probably the first thing to try"; on the den, "\"The
fragment sum everywhere\" is ok to start with", and (2026-12-09), on the den by a tensor step on a block of ones, "Ok to try den as
tensor"; the intra's plane, "ok"; (2026-11-23) "the reason that coefficnets can
afford to scatter is because we already need to load them into registers to expand them anyway"; (2026-11-11, 2026-11-13)
the image whether the carves differ or are equal.

Blake (2026-12-02), on the reader factor: "leave it out of the math for now i guess, in the future if we add non normalized we might need to change, but for now
finre".

Blake (2026-12-01): "we are not doing that, stop saying that, it requires smem round trip when the values are supposed to be
laid out by supply tensor ready".

Blake (2026-12-09), on stating each role's sub-core, streams and hand-off costs in the kernel's own spec: "accept".

Blake (2026-12-10), on a step's width: "64 column rule is fine to change, the point wasn't being specifically 64 it's about that we
don't need to couple our wgmma execution with the execution tile size. if it fits registers and smem etc in our regimes fine with
me"; on the readout's graph (the den in the value step, two slots in flight, one drain a slot, the adds' tokens at the slot's head
and the den added by one lane a row): "Rebuild readout".
