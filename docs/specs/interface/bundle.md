---
id: interface/bundle
spec: The bundle is the internal format: one scaled block a level-side, its u8 rows tile-major and its scales plane-major, and nothing floating stored.
applies-to:
  - "fsla/routing/types.py"
  - "fsla/routing/quant.py"
  - "fsla/routing/factors.py"
---
## What

`RouteFactors(topology, read, write)` holds one `ScaledBlock` a level-side; `RouteFactors.from_levels(topology, read,
write)` is the framework's epilogue, floating levels in and the blocks out. <a id="read-terms"></a>Each of the `H_w` write heads has one read with G terms.
Term g of head w comes from entry g of `routing.read`. The read side has logical axes w and g. Flatten them
as h = w G + g for storage, with g varying fastest. The write side has only w. Let P be H_w G for the read
side and H_w for the write side.

<a id="tile-major"></a>THE ROWS ARE TILE-MAJOR. Prefill stores a level-side's `data` as u8
`[B, P, ceil(T / 64), ceil(width / 16), 64, 16]`, `width` the level's ALIGNED
width ([two topologies](../state/format.md#two-topologies): the bundle's `aligned_topology`, its `topology` the logical) -- a (sequence,
plane)'s 64-token tiles one after another, each tile its 16-digit blocks, each block its 64 tokens' 16 bytes, a token a line.
A stream's last tile is whole, its tokens past `T` zero rows; a row's digits past the level's logical width are zero.
<a id="decode-tile"></a>The [decode producer](../kernels/producer.md#decode-mode) stores a single token as
u8 `[B, P, 1, ceil(width / 16), 1, 16]`. Consecutive blocks occupy consecutive 16-byte lines. The same
digit padding applies. All blocks on both sides use one layout. A one-token prefill keeps its 64-line tiles.
The decode step also accepts such a bundle directly, reading only the first line of each block.

<a id="scales-layout"></a>THE SCALES ARE PLANE-MAJOR, fp32 `[B, P, T]`. A token-major view (`RouteFactors.rows(level, side)`) is a copy for the references.
<a id="layout-follows-consumers"></a>The order of a plane's bytes follows its consumers' access: the values stay token-major.

Nothing floating is stored. `RouteFactors.dequantized()` computes the levels at a call for a consumer that computes on
floating levels; a block's `source` (the producer's floating level) is held only when it requires a gradient. The bundle
carries no liveness: which digits are live is the masks'. Its fields are the stored levels, their scales and the topology;
`__post_init__` checks structure (one block a level at its width, each `ROWS`, one shared prefix a side, one device, fp32
scales), never values, and the op type-gates on the class. A producer owns the topology; the value width is the value
stream's, read off `v.shape[-1]`.

## Why

Blake (2026-12-15): "ok lets use read_terms".

Blake (2026-11-28), on a level's public form: the layout follows the consumers' access ("The layout should follow the
optimal access patterns", 2026-11-13); the scales' layout is a free axis, the fastest where no consumer is slower.

Blake (2026-12-21), on a decode call leaving its routing tile's other 63 lines unwritten, where writing their zeros was
1.4 of the launch's 9.2 microseconds: "2 a is fine".

Blake (2026-12-23), on compact one-line decode tiles, retaining the 64-line prefill layout and accepting
both at the decode step without conversion: "approve".
