---
id: kernels/producer
spec: The producer is one launch a call from a stretch of tokens to the bundle -- every level's projection, its exact solve, its unit-max rows, the term gains and the values -- with optional saved gains and ungained maxima for training.
applies-to:
  - "csrc/fsla/src/produce_prefill/**"
  - "csrc/fsla/src/produce_decode/**"
  - "csrc/fsla/src/common/produce/**"
  - "csrc/fsla/src/common/plan/produce_geometry.h"
  - "fsla/ops/produce.py"
---
## What

Each entry launches one kernel. `fsla.ops.produce.launch_prefill` and `fsla.ops.produce.launch_decode` have
separate descriptors, argument lists and compiled arms. Both take widths, activation kinds and projection
offsets from the layer's declared `Routing` at run time.

Both raw entries read BF16 hidden states shaped `[batch, tokens, hidden]` from a 16-byte aligned
base. Hidden width is a positive multiple of eight. Each sequence occupies consecutive rows.
Sequences may have gaps between them. For multiple sequences the batch pitch in bytes must
cover a sequence, be a multiple of 16 and be below 2^40. Decode also encodes the product of
batch and pitch as a stride, subject to the same limit. Singleton axes impose no condition on
the caller's unused strides. The layer passes compatible views directly and otherwise prepares
aligned contiguous BF16 storage in a single copy. The fused producer rejects non-BF16 hidden
states before allocating outputs. The raw entries reject incompatible layouts before writing outputs.

<a id="aligned"></a>IT WRITES THE ALIGNED TOPOLOGY ([two topologies](../state/format.md#two-topologies)): a level of
any logical width from 1 to 256 is projected and solved at that width (the solve pads its columns from there to the width
class, so no threshold counts them and no exponent sums them, and each solves to a zero digit) and written at
its aligned width, its width class -- every 16-digit block and every mask column of it; the density counts the live digits over the
aligned width (a level with no mask is its logical width's digits live of it). The two [families](families.md) have their own CTA schedules
([Blackwell](producer/blackwell.md)). Both write head-major scales and token-major values. Prefill writes
contiguous routing rows, masks and density. Density has shape `[B, H_w, 1 + G, D]` with a matrix
per sequence and write head. Each writer in the step contributes `(1 + G) D` density bytes
through prefill. The producer also uses an int64 temporary of shape `[B, H_w, R + 1]`,
where R counts write rows and untied read rows. The extra slot is the writer's completion
counter. These counters are live only during production. The raw prefill launch requires
contiguous density and count tensors with 1-byte and 8-byte alignment respectively.
The raw launch checks the effective 128-byte alignment of
each digit tensor before clearing counters or writing outputs.
For a training forward, `save_for_backward=True` sets `save_for_backward=1` on the `produce_prefill`
descriptor and saves [gains and required ungained maxima](../precision/producer-backward.md). Both fused launch functions refuse gradient-bearing
calls before allocating outputs. On CPU and for FP64 inputs, `fsla.ops.produce.produce_prefill`
and `fsla.ops.produce.produce_decode` use the differentiable PyTorch composition. The native schemas mark
every output tensor and output list as writable, including the optional saved planes.

The layer requests `whole_tiles` on prefill. The input and producer descriptor keep the logical token count.
The producer writes every operand to the end of the last 64-token routing tile. Extra positions have zero
digits, scales, values and mask bits, and zero gains and saved maxima when present. Each writer counts live masked digits
over its own physical extent. An absent mask keeps the declared dense ratio. A standalone call keeps its
input length by default.

Softmax, sparsemax and entmax 1.5 are invariant to a common shift of a row. Before adding a
routing bias to a projection, the producer subtracts that logical row's largest bias for the
same head. This preserves contributions smaller than the FP32 spacing at a large common bias.
Tied read levels use the write row. Gains and values are outside this shift. The PyTorch
composition treats the shift as constant for differentiation and the FP64 reference uses the
original biases.

Each enabled gain occupies one column of the same projection. The producer applies softplus to
that column plus its own bias and multiplies the term's first-level scale by the result. It selects
digits and support before applying any gain, including on tied levels. The floating levels used
for the straight-through gradient and the fp64 reference carry that same factor once on level zero.
The sparse mask uses a strict comparison with the final threshold before squaring or rounding.
With backward saves enabled, the producer retains enabled gains as `[B, H_w, gain_columns, T]` in projection order.
It also saves FP32 maxima as `[B, H_w, J, T]` for the J distinct level-zero solves that have
no ungained scale among their uses. Both tensors have a zero-length column axis when empty.
The ordinary forward and the saved variant produce the same operands, masks and density.
Carry, intra and decode receive the scaled blocks without separate gain operands.

<a id="solve-method"></a>THE SOLVE'S METHOD is a free axis -- Newton, Halley, bisection, a sorted or bracketed hybrid, packed
half precision -- chosen by measured speed and held to the producer's accuracy against the fp64 oracle; it has its own
floor, its compiled solve's instruction stream at the card's issue rate.

<a id="decode-mode"></a>Decode accepts one token per sequence and refuses any other length before launch.
It writes [one row per plane](../interface/bundle.md#decode-tile) directly and returns only the bundle
and values. Its descriptor selects the stamp level. A one-token prefill call still uses full routing tiles
and the prefill descriptor.

<a id="the-solve"></a>THE SOLVE'S PASS CAP IS ITS PRECISION DIAL, a count its implementation fixes: a row the cap ends keeps its last bound, a valid bound near tau but not exact, with no refusal.

<a id="quantization-rule"></a>THE QUANTIZATION IS HELD AT ITS OWN SEAM. Every kernel's rule compares on the dequantized
rows, so the rows against the floating levels are checked by both families against the same reference (`tests/oracle/producer.py`):
each level as the rows dequantize it (`digit / 255 x scale` in fp32) against the fp64 level it quantizes, under
`tests/oracle/tolerances.py`'s `PRODUCE_LEVELS`, derived from the digit's and the scale's clauses: `rint`'s half digit, the
digit's one, the scale's `1e-3` and the fp32 roundings, `0.006889` of the row's largest. A level under `1 / 510` of its
row's largest reads as an exact zero inside that share, and an exact zero reads exactly zero.

## Why

Blake (2026-12-23) approved separate kernels and descriptors so each entry compiles only its own choices.
This supersedes the shared mode decision of 2026-12-21.

Blake (2026-12-15): "I agree gain belongs to term".

Blake (2026-11-27): one fused forward for inference and training; (2026-11-13) the order of a plane's bytes follows its
consumers' measured access.

Blake (2026-11-28): "i dont really care about the method as long as its fast and relatively precise"; (2026-11-27) the decode
producer's underfilled grid, accepted; (2026-12-02) "valid bound near τ, but not exact" is fine, "that can be our precision dial, and today its just 16".

Blake (2026-12-19), on the cap as each implementation's own count where the oracle's tolerance holds, a fixed count of
sweeps on Blackwell: "ok to fix".

Blake (2026-12-21), on a decode call's own form, chosen by the descriptor: "The second form for decode is fine. We can
either do it as a specilsization or a separate kernel. I believe we already have two entry points for the produce op for
decode and prefill anyway. But they can converge into one path that switches, I guess our descriptor matched system is the
best way already, as long as it is cuda graph friendly"; on how the descriptor tells the calls apart: "couldn't you just
had as part of the descriptor a \"mode\" like prefill, decode, that we match on, so it's still one unified descriptor".
