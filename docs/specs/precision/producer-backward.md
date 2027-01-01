---
id: precision/producer-backward
spec: The prefill producer's pullback uses stored U8 digits, solver masks, saved gains and required ungained maxima.
applies-to:
  - "csrc/fsla/src/produce_prefill/**"
  - "csrc/fsla/src/produce_prefill_backward/**"
  - "fsla/ops/produce.py"
---
## What

For a U8 digit q and ungained maximum M, the decoded activation is `p = (q / 255) M`.
Use the [solver mask](../interface/masks.md#mask-bit) as the structural support of every
masked activation. Softmax is structurally dense. For the softmax pullback, normalize
the stored digits by their sum and use those probabilities in the softmax Jacobian.
For entmax 1.5 the Jacobian weight is `sqrt(p)` on support. For sparsemax it is one
on support, including when q is zero. A zero Jacobian weight gives no numerical
contribution. Ignore token and digit padding.

For levels after zero, M is the existing scale. For level zero, use the scale of an
ungained use of that solve if one exists, including a tied read. Otherwise the producer
saves M independently of the gain, so a tiny or zero gain needs no division. The FP32
maximum tensor has shape `[B, H_w, J, T]` and follows the distinct solves in projection order,
the write first and then the untied reads. Only the J solves with gains on every use
occupy a column. A tied use never adds another column. The FP32 gain tensor holds one
post-softplus gain per enabled side in projection order. T is the physical scale length.
Padding has zero maximum and gain.

For each level-zero use, the gain derivative is the dot product of its incoming factor
gradient with p. Multiply by `-expm1(-gain)` for the gain logit. Sum each use's gain times
its incoming gradient before applying the shared activation derivative once. An ungained
use contributes with factor one. The softmax normalization is only for its Jacobian.

<a id="backward-launches"></a>The producer selects auxiliary saves at compile time through
`save_for_backward`. Inference does not retain gains or ungained maxima. The backward uses
separate launches with independent work partitions.

## Why

Blake (2027-01-01) approved making producer backward use stored U8 magnitudes and keeping
solver masks as the canonical sparsity information.
