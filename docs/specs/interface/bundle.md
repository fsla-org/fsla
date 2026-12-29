---
id: interface/bundle
spec: The bundle is the internal format: one scaled block a level-side, its contiguous u8 rows and scales plane-major, and nothing floating stored.
applies-to:
  - "fsla/topology.py"
  - "fsla/operands/quant.py"
  - "fsla/operands/factors.py"
---
## What

`RouteFactors(topology, read, write)` holds one `ScaledBlock` a level-side; `RouteFactors.from_levels(topology, read,
write)` is the framework's epilogue, floating levels in and the blocks out. <a id="read-terms"></a>Each of the `H_w` write heads has one read with G terms.
The bundle derives G by dividing the read plane count by the write plane count. Both must be positive and the
division must be exact. `fsla.Topology(widths)` contains only logical widths. It derives physical widths, depth,
leaf count and radix strides. The read side has logical axes w and g. Flatten them
as h = w G + g for storage, with g varying fastest. The write side has only w. Let P be H_w G for the read
side and H_w for the write side.

<a id="contiguous-rows"></a>Each side of each level stores one contiguous u8 tensor
`[B, P, T_storage, W]`. W is the [aligned width](../state/format.md#two-topologies).
The byte offset for a digit is `((batch * P + plane) * T_storage + token) * W + digit`.
The plane order is the same for digits and scales. Positions past the logical digit width are zero.

Prefill rounds T_storage up to a multiple of 64 tokens, including a single-token call. Every extra
row is zero. The tensor base of every CUDA digit and saved residue plane must be 128-byte aligned.
Check the effective address after the storage offset before launching. This is a base requirement.
Adjacent token rows are W bytes apart even when W is smaller than 128.

<a id="decode-tile"></a>Decode requires `[B, P, 1, W]`. Use
`produce_decode` or `RouteFactors.from_levels(..., decode=True)`. A padded prefill bundle is refused
before updating state. Both sides and every level use the same physical token count.

<a id="scales-layout"></a>THE SCALES ARE CONTIGUOUS PLANE-MAJOR, fp32 `[B, P, T]`. A token-major view (`RouteFactors.rows(level, side)`) is a copy for the references.
<a id="layout-follows-consumers"></a>The order of a plane's bytes follows its consumers' access: the values stay token-major.

Nothing floating is stored. `RouteFactors.dequantized()` computes the levels at a call for a consumer that computes on
floating levels; a block's `source` (the producer's floating level) is held only when it requires a gradient. The bundle
carries no liveness: which digits are live is the masks'. Its fields are the stored levels, their scales and the topology;
`__post_init__` checks structure (one block a level at its width, each `ROWS`, one shared prefix a side, one device, fp32
scales), never values, and the op type-gates on the class. A producer owns the topology; the value width is the value
stream's, read off `v.shape[-1]`.

## Why

Blake (2026-12-25) chose contiguous rows, 128-byte tensor bases on both sides, and compact-only
decode. This supersedes the earlier support for padded prefill input at the decode step.

Blake (2026-12-15): "ok lets use read_terms".

Blake (2026-11-28), on a level's public form: the layout follows the consumers' access ("The layout should follow the
optimal access patterns", 2026-11-13); the scales' layout is a free axis, the fastest where no consumer is slower.

Blake (2026-12-21), on a decode call leaving its routing tile's other 63 lines unwritten, where writing their zeros was
1.4 of the launch's 9.2 microseconds: "2 a is fine".

Blake (2026-12-23), on compact one-line decode tiles, retaining the 64-line prefill layout and accepting
both at the decode step without conversion: "approve".
