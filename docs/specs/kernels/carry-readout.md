---
id: kernels/carry-readout
spec: The fold steps the coefficients as register A on the values as B; the readout steps the readers' coefficients as register A on the published image as B and adds its sums from registers on the fp32 output line.
applies-to:
  - "csrc/fsla/src/carry/**"
guide: docs/guides/carry-implementation.md
---
## What

<a id="fold-operands"></a>THE FOLD'S OPERANDS: the coefficients are register A, the tile's leaves on M, expanded in the issuing warpgroup's own
registers and double-buffered; the values are B, read from shared memory through the step's descriptor, the channels on N;
the window's tokens are the K of both. A coefficient is a token's bytes on the tile's digits multiplied out by its rows' scales and the digits' unit
([expansion](carry.md#expansion-form)) and rounded to bf16.

<a id="readout-operands"></a>THE READOUT'S OPERANDS: the image is B, the state the folds publish, in shared memory by descriptor; the readers'
coefficients are register A, the readers on M, expanded in the readout warpgroup's registers, every reader byte multiplied
into its coefficients. <a id="image-either-carve"></a>The state reaches the readout through the image, stored once a window, whether the two sides'
carves differ or are equal; the image is never ringed (a snapshot at the window's top).

<a id="scales"></a>THE SCALES: a write row's bytes are multiplied by the row's fp32 scale where its coefficient is formed. A read row's are
not: the readout's sums leave the reader factor out ([operands](../interface/operands.md#reader-factor)), a read
coefficient being its bytes times the digits' unit alone; the supply copies no read scale. The per-token scale is never moved onto the values: the supply lays them tensor-ready and the step reads them as they
land, where a scale on them would cost a shared-memory round trip. <a id="den"></a>THE DEN, the state's mass and the readers' sums of it, sums the
same bf16-rounded coefficients the value steps use. At both shares and every depth the fold appends eight
columns of ones to its operand, accumulating mass in fp32 in the last eight columns of the 40- or 72-column step.
THE DEN REACHES THE READOUT IN THE IMAGE: a row's last piece is its den, bf16, published with the row
([layout](carry.md#image-layout)), and the readout steps it beside the row's channels. A head in slices loads and stores it in slice 0 alone
([channel share](carry-carve.md#channel-share)).

<a id="readout-graph"></a>THE READOUT'S SLOT, ITS EDGES, its four warps together, a warp a share of the slot's readers: the window's image
waited (its READY edge), once a window; the slot landed (its full edge); its readers' coefficients expanded in the warp's registers from
the slot's staged bytes ([expansion](carry.md#expansion-form)); its steps issued on the image, the readers' sums in its accumulators; the
slot released behind its last read of it (its empty edge) and ITS SUMS ADDED from registers ([adds](#output-adds)); the image released
(its READ edge) behind the window's last slot. A slot of no reader issues no step. The readout's slot as built is the code's
([as built](../../guides/carry-implementation.md#readout-slot)).

<a id="output-adds"></a>THE OUTPUT'S ADDS are issued by the readout: its warps add their sums straight from registers at the readers' output lines,
each warp owning whole channel spans so an add is a full 32-byte sector, by the widest vector reduction the span allows
(`red.global.add.v2.f32` for a lane's two contiguous channels); no panel and no drain ring. The lines are at the
caller's stride `d_v` and an 8-channel group past it is not added (a CTA-uniform bound a group,
[true d_v](../interface/two-contracts.md#true-d-v)). The output's line across CTAs
is fp32, and the intra adds into the same plane. The adds leave the multiprocessor by its global-memory queue for the L2's reduction units, each 128 bytes costing it the card's `global.reduce` cycles of `red.global.add.v2.f32` (`rows` `own` where the lines are the CTA's, `spread` where every CTA's share them). THE FINISH sums `num` and `den` in fp32 and divides and writes `y` once,
in bf16.

## Why

Blake (2026-12-13), on a tensor den at both shares: "that smy preference too". On the fold: "its ok to fuse fold as well".

Blake (2026-12-13), on leaving the den output instruction sequence to the implementation:
"is not something i care about, why would i".

Blake (2026-11-29), asked "is it coefficients as register A, leaves on M, with values on B?": "yes"; "thats why i am
saying we change readout to have image on B."; on the adds, "probably the first thing to try"; on the den, "\"The
fragment sum everywhere\" is ok to start with", and (2026-12-09), on the den by a tensor step on a block of ones, "Ok to try den as
tensor"; the intra's plane, "ok"; (2026-11-23) "the reason that coefficnets can
afford to scatter is because we already need to load them into registers to expand them anyway"; (2026-11-13), on the
image whether the carves differ or are equal: "i think it may be likely the divergent form is optimal even when aligned, and
tbh is it even worth building a unique aligned form now? ... ok".

Blake (2026-12-02), on the reader factor: "leave it out of the math for now i guess, in the future if we add non normalized we might need to change, but for now
finre".

Blake (2026-12-01): "we are not doing that, stop saying that, it requires smem round trip when the values are supposed to be
laid out by supply tensor ready".

Blake (2026-12-09), on stating each role's sub-core, streams and hand-off costs in the kernel's own spec: "accept".
