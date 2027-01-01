---
id: kernels/decode
spec: Decode is its own kernel, one launch a step: a sparse gather-GEMV over the state's pages, a wave of resident CTAs dividing the write heads evenly, deposit before readout, one joint sum a head.
applies-to:
  - "csrc/fsla/src/decode/**"
  - "fsla/ops/decode.py"
---
## What

<a id="arm"></a>The build generates one compilation unit per arm. Each implementation declares its key
(`csrc/fsla/src/decode/<family>/arms.bzl`, [families](families.md)); the widths, the state's level order and the operand storage
types are run-time addressing. Its operands are read from the bundle's own views by the step itself; <a id="no-masks"></a>it
takes no mask and no density: the step ballots its digits. One wave of resident CTAs divides the call's write heads
among them by arithmetic, with no work queue. A VISIT is a CTA's share of one head: it stages the write head's and its `G` read
terms' digits, <a id="touched-set"></a>lists the touched set (the union of the write and the read supports) over the state's
level order as an exact mixed radix a set, the write's and then each term's, a leaf taken by the first set that holds it, and
walks the touched pages update-then-read. The deposit lands once before the row is read.
<a id="joint-coefficient"></a>THE READ TERMS ARE ONE SUM: a leaf's read coefficient is the sum over the terms of each term's
[factor](../interface/operands.md#term-factor) times its digits, formed in fp32 before the state is read, so a leaf is read
once and a head keeps one numerator and one mass whatever `G` is. Global atomics join them across the head's CTAs. Once all
contributions have arrived, the write head's finish applies the [readout's arithmetic](intra.md#readout) within the step: it
adds eps once to the mass and writes one bf16 vector per write head. A zero factor contributes nothing and an all-zero read
returns zero. A read-only leaf needs its hi line and its own tail.
A written leaf also needs its lo line ([`format.md`](../state/format.md#value-layout)). The step updates the state
in place. The Blackwell implementation reads each eight-byte tail independently because a different CTA can
write the other tail of the pair.

The step takes only [compact routing rows](../interface/bundle.md#decode-tile). The native entry checks
the shape `[B, P, 1, W]` and 128-byte base alignment of every read and write digit tensor before launch.
Each staging lane reads one 16-byte chunk. Consecutive chunks and consecutive term rows have no gaps.

The output, state, joint rows and arrival counts each occupy a separate byte range, disjoint from
all input rows, scales and values. Read-only inputs may alias. A caller handing a sequence to another
stream orders its steps. The step records use of the state plane and both scratch buffers on the
consuming stream so they survive a release of the sequence while the step is in flight.

### Read terms and numerical limits

Recurrent decode accepts **1, 2, 4, 8 or 16 read terms per write head**. A layer that continues a prefill
with decode must use one of these counts for both calls.

The sum of the read coefficients for each leaf must fit in FP32 before it multiplies the state.
For example, two terms that each assign weight 2¹²⁷ to the same leaf overflow this sum. With a fresh
unit value deposited at weight 2⁻¹⁶, the exact numerator and mass would each be 2¹¹². The earlier
overflow can still make the output nonfinite.

For a leaf outside the write digit support, decode saves bandwidth by omitting the low mantissa byte.
The resulting truncation rounds toward negative infinity. A large channel can set a coarse quantum
for the other channels in its group of 32. For example, a unit deposit of `(65536, 1, -1)` with the
remaining channels zero is exactly representable. A later read of that leaf alone reconstructs
`(65536, 0, -4)` before normalization. Such inputs can exceed the measured decode output tolerances.

Live write digits select both mantissa planes even if the write scale is zero. An effective write
weight of zero leaves every stored byte unchanged, including the exponent of a group rounded to zero.

### <a id="its-cells"></a>Its cells

The step is measured and priced on DECODE CELLS, a cell kind of their own in fsla-devtools' registry (`decode.json`):
one step's input -- the token's routing at a stated density on each level-side (`dense`, or `k<n>` live digits), its
depth, its write heads and the `G` read terms a write head, its value width -- and the state it steps from (`fresh`, the
empty state, or `carried`, a drawn one). An implementation's spec states each decode cell's irreducible work
([families](families.md#the-irreducible-work)), and its
timing entries run on every decode cell (`measure/subjects.py`'s `kernel_decode`, the cell's operands and state built by
`measure/cells/decode.py`), and `:time` covers the two 256 × 256 cells and the sparse and dense four-level cells listed in
the implementation spec. A layer cell's decoded token is the layer's (`projected_decode_empty` from an empty state, `projected_decode_populated` from the state its prefill leaves). The producer and layer subjects copy the timed token or continuation suffix into
independent contiguous storage during setup so the launch closure can release the original sequence.

## Why

Blake (2026-12-15): "Yes, one vector per write head".

Blake (2026-12-21), on every term's factor folded into a leaf's read coefficient, so that a head has one sum: "basicalyl we
fold all g into one sum? yeah thats right"; on an even split of the heads by arithmetic in place of the work queue, and on the
write's leaves and then each term's, a leaf an earlier set holds skipped, in place of a product of the levels' unions: "ok".

Blake (2026-11-24): "decode doesn't need it, once again it has its own design"; (2026-11-27) decode takes no mask, its step
ballots the digits it loads.
Blake (2026-12-02): decode gets brand-new cells, a decode cell kind in the shared registry (`G`, depth, `d_v`, the routing
and density, the state it steps from), so its work function prices it and the bench can time it.
