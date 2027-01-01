---
id: kernels/carry-backward-read/blackwell
spec: The ascending scan contracts each entry snapshot with the signed output seeds and reproduces forward deposits across segment boundaries.
applies-to:
  - "csrc/fsla/src/carry_backward_read/**"
guide: docs/guides/blackwell/carry-backward.md
---

## What

Consume the [ascending plan](../carry_backward_plan/blackwell.md) for the current segment
in the [attention pullback](../prefill-backward.md). The caller supplies FP32 numerator and
denominator seeds, additive FP32 read-factor destinations, high-byte digits, per-level
scales, token-packed structural masks, values and optional in-place replay pages. A gradient
is with respect to the weighted dequantized factor. Every term has its own destination even
when the original solve was shared. Preserve existing destination values. Never issue an
update to an inactive or padded digit or token.

Use the same depth, channel share, window and physical writer decomposition as forward.
Reserve 512 tensor columns. Four scheduling warps feed two twelve-warp teams, as in
[forward carry](../carry/blackwell.md). Each team has four warps for digit transfer,
four for value or seed supply and four for arithmetic. A deposit destination has one
issuer throughout the scan. A contraction stripe stays with its team through the last
digit reduction. For each window, publish the entry image, contract it and then
deposit. All state owners publish even if their streams have no work.

### State and ownership

For each window, expose the entry state before writing to it. Reproduce the same state
page import and export, physical token grouping, product order, sparse value MMA and
selector MMA as [forward carry](../carry/blackwell.md). In a stateless call omit contraction
in the first window and deposit in the last. A single stateless window makes no contribution.
With an in-place boundary import each owned slot before overwriting it, execute both phases
even on the last partial window and export the updated state.

A physical cluster contains only CTAs from the same writer and channel slice. Ascending
selection uses forward occupancy. If the numerical scan cannot support the chosen group,
retain the forward deposit box, packet membership and order. Contract locally with the same
leading line as the deposit. Recompute the contraction ranges for that placement.

### Contraction

Issue dense M128 BF16 tensor operations over 16-channel steps. A holds the staged numerator
seed, B the value portion of the entry snapshot. Both are channel-contiguous. Accumulate
in FP32 and add the denominator seed times the rounded entry mass once on slice zero.
The signed seed conversion has the [ordinary BF16 range limitation](../../precision/formats.md#scale-range).
There is no mass contribution from the other channel slices.

Each rank owns 32 token rows. A lane contracts its token against a rectangle of 16 leading
digits and up to 16 secondary digits. Each target multiplies the other factors and their
own scales. A zero high byte never suppresses a derivative. Emit the leading vector after
the secondary axis, a secondary contribution per column and one contribution per remaining
axis per rectangle. For depth one the derivative is the contraction itself.

## Irreducible work

Let U count writers, G read terms, T logical tokens, C channels, N logical leaves,
L the sum of logical digit widths and P the sum of aligned widths. For a stateless
whole-window call let A be the number of tokens after the first window and B the number
before the last. The following are full-support dimensions. Sparse support can eliminate
work and change the emitted gradient reductions.

| Timing draw | U | G | C | N | P | A | B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense and alternating depth 4 at 16,384 | 4 | 4 | 64 | 65,536 | 64 | 12,288 | 12,288 |
| Alternating depth 3 at 8,256 | 4 | 4 | 64 | 4,096 | 48 | 4,160 | 8,192 |
| Alternating depth 4 at 65,536 | 4 | 4 | 64 | 65,536 | 64 | 61,440 | 61,440 |
| Alternating depth 2 at 65,536 | 4 | 1 | 64 | 65,536 | 512 | 61,440 | 61,440 |

One pass over needed operands reads U times B(P+4D+2C) writer bytes and
A(G(P+4D)+4(C+1)) read and seed bytes, with D levels. Each active output digit
requires one FP32 addition to its destination. There are at most UAGL such slots,
each summing N divided by that level's width contributions. Factor products are
common across channels. Each distinct token and leaf requires a channel contraction
with C multiply-adds and one scalar mass contribution. For full support this gives
2UN(C+1)(A+B) scalar FLOPs when the channel contraction is reused across terms.
Mask and density counts are in the planner's [input table](../carry_backward_plan/blackwell.md#irreducible-work).
The timing calls have no state page traffic.

## Oracle rule

Evaluate the signed recurrence in FP64 at the actual stored operands. For each
slot also propagate the magnitudes of its contributions before cancellation.
Use the absolute entry and add the writer magnitude times absolute values with
a unit mass column. Contract that magnitude with the absolute seeds, then sum
over the other axes using the absolute read factors. Exclude inactive targets.
No state from a different window may enter the magnitude.

For D levels, T physical tokens and channel share s, set u = 2⁻²⁴ and b = 2⁻⁸.
Use the [forward accumulation assumptions](../carry.md#oracle-rule), including
one FP32 ulp per tensor step and exact preservation by zero-product steps.
The writer path has two BF16 roundings, the scale unit, D scale multiplies,
D−1 other digits and the final mass merge. A leaf receives at most T/16
packets per partial. Its multiplicative bound is

    F = (1+b)² (1+u)^(2D+1) (1+2u)^(T/16).

For target level l, bound global additions J by the number of channel slices
times the product of all other aligned widths. Separate terms have independent
destinations. Count two BF16 rounds for the image and numerator seed, s/16
tensor steps, a mass multiply and add, dequantization and products of the
other factors and two local sums of at most 16 terms. The bound becomes

    H = F (1+b)² (1+2u)^(s/16) (1+u)^(2+4(D−1)+30+J).

For the replay output use F and J = 0. Allow FP64 evaluation of both the
signed reference and magnitude with r = n 2⁻⁵³ / (1−n 2⁻⁵³) and
n = 2(T+J) + 4s + 100. This covers token and window additions, channel
and leaf sums and local products. Multiply each slot's operand magnitude
by (H−1+r)/(1−r) or its replay counterpart. For a stored channel add one
s24 quantum at the group's upper magnitude, the absolute reference plus
the pre-store allowance. Mass has no store quantum. A zero magnitude
requires exact zero. The bound assumes finite normal arithmetic.

## Why

Each read gradient needs the state that existed before its query window. Replaying
deposits from the segment entry recovers these states with one persistent image
and avoids saving a state per window. Multiplying all other factors directly
preserves derivatives through a zero digit on live structural support.
