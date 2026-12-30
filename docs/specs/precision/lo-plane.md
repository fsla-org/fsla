---
id: precision/lo-plane
spec: The saved prefill producer writes signed residuals, gains and required ungained maxima for its activation derivatives. The sparse mask carries structural support.
applies-to:
  - "csrc/fsla/src/produce_prefill/**"
  - "fsla/ops/produce.py"
---
## What

For a pre-gain activation p and its maximum M, the forward operand stores `hi = round(255 p / M)`.
When `lo=True`, the producer also stores `lo = rint(254 (255 p / M - hi))` in [-127, 127].
The residual plane has the same contiguous layout and 128-byte base alignment as the upper
plane. Interpret the residual bytes as signed int8. The reconstructed activation is
`(hi + lo / 254) M / 255`. The attention computations use the high byte and the existing
weighted scale. The residual only refines the activation used by the producer derivative.

An exact zero has two zero bytes. A sufficiently small positive activation also has two
zero bytes. The producer's [structural mask](../interface/masks.md#mask-bit) records the
solver's strict support in both forward variants. Use this bit for sparsemax membership
even when the reconstructed activation is zero. Entmax 1.5 also uses the square root of
the reconstructed magnitude. Softmax is dense. Ignore all physical padding.

For levels after zero, M is the existing scale. For level zero, use the scale of an
ungained use of that solve if one exists, including a tied read. Otherwise the producer
saves M independently of the gain, so a tiny or zero gain needs no division. The FP32
maximum tensor has shape `[B, H_w, J, T]` and follows the distinct solves in projection order,
the write first and then the untied reads. Only the J solves with gains on every use
occupy a column. A tied use never adds another column. The FP32 gain tensor holds one
post-softplus gain per enabled side in projection order. T is the physical scale length.
Padding has zero residual, maximum and gain.

For each level-zero use, the gain derivative is the dot product of its incoming factor
gradient with the ungained activation. Multiply by `-expm1(-gain)` for the gain logit.
Sum each use's gain times its incoming gradient before applying the shared activation
derivative once. An ungained use contributes with factor one.

<a id="backward-launches"></a>The producer selects saves at compile time. Inference does
not retain these planes. The backward uses separate launches with independent work partitions.

## Why

Blake (2026-11-27): "it can save its lo for the backward when gradient is on right?"; (2026-11-28) "ok"; the signed form at
254 (2026-11-30): "ok".
