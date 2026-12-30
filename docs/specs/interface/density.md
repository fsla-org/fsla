---
id: interface/density
spec: Prefill takes a contiguous uint8 density per sequence, write head, side and level. Density estimates work. Only the masks authorize skipping.
applies-to:
  - "fsla/operands/masks.py"
  - "fsla/ops/prefill.py"
---
## What

<a id="rows"></a>Prefill takes one contiguous `torch.uint8` tensor `[B, H_w, 1 + G, D]` on the
routing device. Each writer is a sequence and a write head of this step. Its index in the
flattened leading dimensions is `b * H_w + h`. Its matrix has one row per read term in
order, followed by the write at row `G`. Level is the fastest axis. Even a single writer
retains both leading dimensions. The tensor occupies `B * H_w * (1 + G) * D` bytes.
The input is read as bytes and requires no alignment beyond its dtype.

<a id="logical-width"></a>For a present mask, count set bits for the writer over the bundle's
token rows and the level's logical digits. The producer counts the sparse solve's strict
support, including active digits that round to zero. The denominator is the number of token
rows times the [aligned width](../state/format.md#two-topologies).
The layer's final tile includes its zero token padding. A standalone call uses the bundle's
token count and ignores unused bits in its last word. An absent mask declares all logical
digits live, giving the logical width divided by the aligned width. The producer shares the write count with each tied read.
Custom input density follows the actual mask supplied for each row.

With `live` and `total` defined above, round to the nearest 256th, ties upward, and store
`b = clamp((2 * 256 * live + total) // (2 * total), 1, 256) - 1`. The encoded fraction is
`(b + 1) / 256`. All bytes are valid. The boundary checks shape, dtype, contiguity and
device without reading values on the host. A byte of 255 does not prove that every bit is
set. Decode takes no density.

<a id="independence"></a>The planner estimates work under the assumption that digit activity
within a level is independent given the writer's density. Density can guide the choice of
layout. Mask eligibility is independent of that estimate.

## Why

Blake (2026-11-24): "The reason I said declared never detected was cause I couldn't think of a good way to do it. This
seems like a good one."; "weights should be outside the masks ... They need not be coupled, and are independent variables
really"; "a flag that says \"this is all dense\" that we can read to skip loading those masks for the OR, and also to skip
producing those masks"; "It's fine if we mark something as dense when it's possible it's like 99.99 due to rounding";
(2026-11-29) "(b+1)/256 is fine then"; "yeah this is our declared assumption, its related to our idea that per level, the
sparsity patterns are independent per digit".
