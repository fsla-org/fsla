---
id: precision/formats
spec: Every accumulator is fp32 or an exact integer; storage and operands are one family on every card: u8 rows, raw bf16 values, bf16 MMA operands, a bf16 output.
applies-to:
  - "csrc/fsla/src/**"
  - "fsla/ops/**"
  - "fsla/operands/quant.py"
---
## What

| component | storage and operands | accumulation |
|---|---|---|
| the route bundle | every level, either side, dense or sparse: u8 at its row max (255), a zero a zero, an fp32 scale a (token, level) | -- |
| the values | raw bf16, `v_proj`'s output as it is | -- |
| the stored state | s24 a leaf-channel at an s8 exponent a (leaf, 32-channel group); the mass fp32 ([page](../state/page.md)) | -- |
| the fold | bf16 factor times exact byte, rounded to bf16 as in [carry](../kernels/carry.md#expansion-form), raw bf16 values | fp32 |
| the carry read | bf16 state image and bf16 coefficient without read scales | fp32 |
| the intra | a window's pair products of rows exact (an integer u8 MMA, or a bf16 MMA on digits widened exactly at staging); the pair's weight bf16; the values bf16 | fp32, or the integer MMA's exact sum |
| the output planes | one joint numerator and mass per token and write head, including read scales | fp32 inside a CTA and across CTAs |
| decode | the bundle's token, the stored state | each written element updated in fp32, rounded to its group's unit |
| the joint read | each term's scale product times its numerator and mass | fp32 across the G terms of a write head |
| the output | one quotient per write head with eps added once to the joint mass, written in bf16 | fp32 through the division |

<a id="scale-range"></a>**Scale range.** Prefill folds the u8 normalization into the writer factor once per token
and head to avoid repeating it for every token pair. Scale products and normalization use fp32. Even with finite
inputs and a representable final weight, scale products and intermediate weighted scores can overflow or
underflow on the first token.

For example, take four levels with matching one-hot rows, each with read scale 2³⁰ and write scale 2⁻³⁰.
The exact pair weight is one. Both scale products, 2¹²⁰ and 2⁻¹²⁰, fit in fp32, but the writer factor
2⁻¹²⁰ × 255⁻⁴ rounds to zero before the kernel applies the digits. Extreme scales can produce zeros or NaNs.

An intermediate score can overflow even when both prepared factors are normal fp32 values. Take four
width-16 levels with matching one-hot rows, each with read scale 2²⁵ and write scale 2⁻²³. The exact pair
weight is 2¹⁰⁰ × 2⁻⁹² = 256. Intra applies the read factor first, so the weighted score reaches
approximately 2¹⁰⁰ × 255⁴, beyond fp32 range, before the writer factor 2⁻⁹² × 255⁻⁴ can bring it back down.

Carry rounds the fp32 state to bf16 when publishing the readout image. A finite state value near the
fp32 limit can round to infinity even when applying the read weight first would give a finite result.
For example, (2²³ − 1) × 2¹⁰⁵ is finite in fp32 and rounds to infinity in bf16. The persistent state
write reads the fp32 accumulator directly, so this conversion affects only the readout image.

For a finite conversion to BF16 with gradual underflow and no overflow, rounding to nearest
moves a normal input by at most 2^-8 of its magnitude. Below 2^-126, adjacent values differ by
2^-133. The projection, decode and prefill comparisons use `bf16_rounding` in
`tests/oracle/tolerances.py` for this final conversion. Exact zero rounds to zero.

A u8 byte is exact in bf16. The [joint readout rule](../kernels/intra.md#tolerances) charges the weighted sum
on both planes before division and one final narrowing. THE OUTPUT LINE IS FP32: a CTA's partials and its adds across CTAs are fp32, with no
per-channel bound, no state-carried maximum and no line choice on the device; an f16 line is taken only if a measurement
shows the output's adds bind. <a id="mma-form"></a>THE COMPUTE IS NOT TIED TO INTEGER MMAS: a kernel's MMA form for the u8 digits -- an integer
MMA, or a bf16 MMA on the digits widened exactly at staging with fp32 accumulation -- is chosen per card from the device's
facts in its descriptor, by measurement, where the primitive is defined; both are exact. <a id="cut-int8"></a>The B200 builds the intra's
Grams in u8 at the full INT8 rate and, where every level of the call has 16 digits, so that a level is one bf16 step as it is one
u8 step, in bf16, its scores fp32 with no conversion; a card whose INT8 rate is cut gets its form when it is a target, widening on chip inside the
intra's Gram step only. Each component has one form across densities and cards unless measurements show none wins
everywhere. The family's error class is the bf16 output store's own, accepted on every card.

For [prefill derivatives](../kernels/prefill-backward.md) use signed FP32 seeds, reductions and
adjoint boundaries. The FP32 mass adjoint can be negative. Forward storage and internal page
rounding use identity cotangent transport. Any narrowing of signed contractions requires its
own numerical comparison.

The ascending carry contraction stages the FP32 numerator seed in BF16. As with
the forward state image, an extreme finite operand can overflow this conversion.
For example, take two equally weighted leaves with masses 0.5 and channel states
+0.25 and −0.25. The joint numerator is zero and the denominator is 0.5. With a
BF16 output cotangent of 2¹²⁷, division by 0.5 plus the readout epsilon gives a
finite FP32 seed that rounds to infinity in BF16. Both exact read derivatives are
finite. The conversion uses ordinary rounding without saturation. Error bounds
for normal finite arithmetic do not cover this range failure.

### Decode precision and range

A read-only leaf uses the high 16 bits of each signed 24-bit mantissa and its shared
exponent. This saves a low-byte load. A leaf being updated uses the full stored mantissa.
The two paths can differ by more than a final BF16 rounding step, especially when
channels in one 32-channel group have very different magnitudes.

For example, store (65,536, 1, −1) in the same group with unit mass. A subsequent
read of that leaf while writing elsewhere can yield (65,536, 0, −4) in BF16.
Using all stored bits before division gives approximately (65,535.34, 0.99999, −0.99999)
in FP64. The read-only path can exceed the ordinary output tolerance in this case.
It leaves the stored page intact.

Decode adds read coefficients before multiplying by the state. Two coefficients
of 2¹²⁷ on one leaf overflow the FP32 sum even when multiplying by a state value
of 2⁻¹⁶ would make the exact final product finite. The coefficient sum itself must
stay in range.

## Why

Blake (2026-12-17): "Migrate to precomputed scales and a joint plane, including the affected callers and specs".

Blake (2026-12-15): "Joint only" and "per head for simplicity, knowing we may be able to optimize later".

Blake (2026-11-09): operands are the bf16 family; (2026-11-28) "lets just be simple and use raw bf16"; "sure, conversion is
cheap"; "defer o1"; (2026-11-30) "lets start fp32, with the fp16 as a known follow up if needed".
