---
id: interface/masks
spec: The write and each read term have one mask bit per (head, level, token, digit). On the prefill a 0 is the caller's guarantee the row is zero, and decode takes none.
applies-to:
  - "fsla/operands/masks.py"
  - "fsla/ops/prefill.py"
---
## What

`fsla.Masks(consumer, read, write)`: `write` one int32 tensor a level, `read` one such tuple per term of the read (an entry may be
`None`, dense; a producer may reuse a tensor when it guarantees shared support); `consumer = "prefill"`. A level's mask is int32 `[B, H_w,
ceil(T / 32), width_l]` per write or read term, `width_l` the level's ALIGNED width
([two topologies](../state/format.md#two-topologies)), token-packed: bit `t % 32` of word `t // 32` is token `t` live at
that digit; bits past `T` are zero, and so are the bits of the digits past the level's logical width. The masks are validated for shape, dtype and device, never for their values.

The prefill's published math is over the rows and the values. The fp64 oracle takes no masks. A mask bit of 0 is the caller's guarantee that the entry's
row is zero (if it is not, the result may be wrong); a bit of 1 guarantees nothing. How the kernels use the bits is not
exposed: <a id="suggestion"></a>the masks are a suggestion the kernels may take. Decode takes no mask: its step ballots the digits it loads.

<a id="mask-bit"></a>The producer emits the prefill's masks, its bit saying the quantized u8 digit is nonzero (balloted in the epilogue that
writes it). <a id="no-mask-dense"></a>A write level or read term's level whose declared activation cannot make exact zeros has no mask (absent, dense) and the density
byte of its logical over its aligned width (255 where they are one), from the declaration and never from the data; one that can make zeros always gets its mask from the producer. The helpers
`fsla.masks_and_density(routes)` and `fsla.density_of_masks(routes, masks)` build them on the operands' device with no
host read. For custom inputs the helper computes each mask from its own stored digits, even when the
topology describes a shared solve. <a id="known-dense"></a>A caller of `fsla.masks_and_density` can name the levels it knows are dense, its optional argument
`dense`: they get no mask. Nothing is skipped where there is no mask, so naming a level that has zeros costs time and
changes no result.

## Why

Blake (2026-12-15): "I mean the oracle also shouldn't take masks".

Blake (2026-11-24): "if it's zero you are guaranting to use this value is zero. If it's not zero, you will get a wrong
answer. If it's 1, it can be anything"; (2026-11-28) "one mask per (head, level) including write"; (2026-11-29)
"1. suggestion"; (2026-11-24) "like if it's declared no zeroes, we just don't make the masks".

Blake (2026-12-21), on a caller with no declared activation whose levels are dense: the helpers we expose "should take in a
param that says skip building mask here i know its dense, and we just pass that in".
