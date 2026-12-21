---
id: kernels/decode
spec: Decode is its own kernel, one launch a step: a sparse gather-GEMV over the state's pages, a wave of resident CTAs visiting write heads from a work queue, deposit before readout.
applies-to:
  - "csrc/fsla/src/decode/**"
  - "fsla/ops/decode.py"
---
## What

At `T = 1` every tiling decision is degenerate. <a id="arm"></a>An arm's key is its implementation's
(`csrc/fsla/src/decode/<family>/arms.bzl`, [families](families.md)); the widths, the state's level order and the operand storage
types are run-time addressing. Its operands are read from the bundle's own views by the step itself; <a id="no-masks"></a>it
takes no mask and no density: the step ballots its digits. One wave of resident CTAs VISITS write heads from a work queue: a
visit stages its write head's and its `G` read terms' digits, <a id="touched-set"></a>enumerates the touched set (the union
of the write and the read supports) over the state's level order as an exact mixed radix, and walks the touched pages
update-then-read. The deposit lands once before any term reads the row. Global atomics keep a numerator and
mass per term, omitting the term factor. Once all contributions have arrived, the write head's finish
applies the [same joint read as prefill](intra.md#readout) within the step. It scales each pair by that term's
factor, sums all G pairs in fp32, adds eps once to the mass and writes one bf16 vector per write head.
A zero factor contributes nothing and an all-zero read returns zero. A read-only leaf pulls its record alone (its read window:
its hi line and its pair's tails, [`format.md`](../state/format.md#value-layout)), a written one its lo line too. The step
updates the state's plane in place. No family's implementation is built.

### <a id="its-cells"></a>Its cells

The step is measured and priced on DECODE CELLS, a cell kind of their own in fsla-devtools' registry (`decode.json`):
one step's input -- the token's routing at a stated density on each level-side (`dense`, or `k<n>` live digits), its
depth, its write heads and the `G` read terms a write head, its value width -- and the state it steps from (`fresh`, the
empty state, or `carried`, a drawn one). An implementation's spec states each decode cell's irreducible work
([families](families.md#the-irreducible-work)), and its
timing entries run on every decode cell (`measure/subjects.py`'s `decode_step`, the cell's operands and state built by
`measure/cells/decode.py`), and its `:time` and `:floor`, declared next to it when it is rebuilt, are on
`decode-alt-k4-256x256-carried-h4-s7106`. A layer cell's decoded token is the layer's (`layer_decode` from an empty state, `layer_decode_populated` from the state its prefill leaves), not the step's.

## Why

Blake (2026-12-15): "Yes, one vector per write head".

Blake (2026-11-24): "decode doesn't need it, once again it has its own design"; (2026-11-27) decode takes no mask, its step
ballots the digits it loads.
Blake (2026-12-02): decode gets brand-new cells, a decode cell kind in the shared registry (`G`, depth, `d_v`, the routing
and density, the state it steps from), so its work function prices it and the bench can time it.
