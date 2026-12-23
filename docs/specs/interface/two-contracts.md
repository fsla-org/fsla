---
id: interface/two-contracts
spec: The layer chooses whole eight-channel value pieces and the producer writes them directly. Each op keeps its input width through its output and pads only inside its CTA.
applies-to:
  - "fsla/ops/prefill.py"
  - "fsla/ops/decode.py"
  - "csrc/fsla/fsla_api.cpp"
---
## What

| | accepts | with the rest |
|---|---|---|
| the API (`prefill`, `decode_step`, `FSLA`, `fsla.dense_state`) | any logical level width from 1 to 256, any length; `FSLA` a logical `d_v` from 1, `prefill` whole 8-channel pieces through 128 and `decode_step` through 64 | the producer writes each level in the aligned topology, the next power of two at or above 16 (the `-inf` logit's solve: a zero digit past the logical width), the bundle and the state carrying both ([two topologies](../state/format.md#two-topologies)); `prefill` and `decode_step` keep `v` and `y` `d_v` wide, `FSLA`'s producer writes `v` at `d_v` rounded up to 8 |
| a kernel | the descriptor's shape: `B_l` a power of two at or above 16, the caller's `d_v`, `N` a multiple of 16, a call of whole 64-token row tiles, the internal format's rows and values | refuses by name; never pads an operand in memory |

The seam is the only translator of level widths. A padded digit gets amplitude exactly zero (`-inf` before the solve), so it
is never live, read or written, and no kernel code knows padding happened.

<a id="true-d-v"></a>THE VALUE WIDTH IS NEVER PADDED FROM ANY INTERFACE'S POINT OF VIEW: the bundle, the descriptor, the launch
object and every tensor between ops (`v`, the fp32 planes `num` and `den`, `y`) carry the caller's `d_v`. A kernel's tile
-- the carry's channel share and slices, the intra's and the readout's steps, each its implementation's -- is its own choice, padded inside the CTA: its HBM edges read the values and write their outputs at stride `d_v`,
only the channels `d_v` covers, a CTA-uniform bound a channel group, and the tile's pad is computed whole on chip from
zeros and never stored. The state's 32-channel group is its storage format ([stored width](../state/format.md#stored-width)),
no width of the call.

<a id="unaligned-edge"></a>THE PREFILL OP TAKES A `d_v` OF WHOLE 8-CHANNEL PIECES, UP TO 128, and refuses any other by name
(`fsla.ops.prefill.VALUE_PIECE`): at stride `d_v` every edge's access -- the carry's 16-byte value pieces, the intra's
tensor map (16-byte strides), the fp32 pair adds, the readout's 16-byte lines -- needs it. The op knows nothing of
padding; its descriptors' value-width ranges end on 8-channel steps. A direct caller of another width pads its own values.
The decode op takes the same eight-channel pieces through 64 channels. Its values, state and output must agree
on that width. Both ops reject partial pieces before dispatch. A direct caller that uses both ops pads to the
same multiple of eight for both and keeps only the logical channels of the output.
THE LAYER (`fsla.FSLA`) takes any `d_v`: its producer writes the values at `d_v` rounded up to 8 (`op_d_v`), the zero
channels made by zero rows of the value projection in the same GEMM, no copy of the values; its state is the op's, at
`op_d_v`; the output projection's weight is read padded per head with zero columns to `op_d_v` (a cached no-grad copy at inference,
built in the graph in training: gradients reach only the real columns), so the op's `y` feeds it as it stands, no copy.

For prefill the layer chooses the logical token range and requests whole 64-token output tiles from the
producer. The op sees that physical length on every operand. The layer discards the unused output suffix.
Padded positions have zero digits, scales, values and stored mask bits, even when routing has bias. They
leave the state unchanged. Decode still supplies exactly one token.

The producer's own tests prove its padding (`tests/integration/test_padding_seam.py`): the oracle over its aligned data
equals the oracle at the logical widths, a level solved at its logical width and written zero-padded is the ruled `-inf`-logit
pad, and the density counts the aligned width; kernel-boundary tests call the launch surface with an unpadded level width and a
value width off the piece and assert the refusal (`csrc/fsla/src/carry/tests/test_carry_contract.py`), and a call not of whole 64-token
tiles is refused by the carry's `refuses` arms.

## Why

Blake (approved 2026-12-01): "Padding happens once, on the host, so every kernel sees only its exact shape and refuses
anything else."

Blake (2026-12-03): "the padded d_v is the arm's tile width, not a layout"; "the producer pads the topology only; d_v stays
true in HBM with the kernels' edge checks"; d_v is never padded from any interface's point of view -- the padding happens
only inside the CTA during execution, a translation no user ever sees; the arm's tile width is the kernel's internal choice
and the state's 32-channel group its own storage layout. Blake (2026-12-03), on a `d_v` off the piece: the op accepts
only a multiple of 8 up to 128 and refuses others by name, a direct caller padding itself; the descriptors state `d_v` in
multiples of 8; the layer's producer writes the values at `d_v` rounded up to 8 (zero columns, no extra copy) and hands
`y` back unpadded.

Blake (2026-12-09), on a call that is not whole 64-token tiles: "its just like our carry only accepting certain d_v. caller
needs to pad, and thats at the layer level, not the op".
