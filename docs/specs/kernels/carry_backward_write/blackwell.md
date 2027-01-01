---
id: kernels/carry-backward-write/blackwell
spec: The descending carry contracts an unmodified exit adjoint for each window before accumulating its read-weighted seeds.
applies-to:
  - "csrc/fsla/src/carry_backward_write/**"
  - "csrc/fsla/src/common/carry/adjoint.cuh"
guide: docs/guides/blackwell/carry-backward.md
---

## What

Use the write consumer of the [backward plan](../carry_backward_plan/blackwell.md).
Each CTA owns one writer, a persistent leaf box and a channel slice. The true width picks
32 channels below 64 and 64 otherwise. The four schedule warps and sixteen worker warps
have the same [ownership modes](../carry_backward_read/blackwell.md) as ascent.
Each deposit destination has one issuer for all terms. Each contraction stripe has
one writer list. Its values and digit gradients are additive FP32 destinations.

Visit windows from last to first. A fresh call starts with zero adjoint, skips contraction
on the last physical window and skips deposit on the first. A segmented call imports
and exports the same signed FP32 boundary in stored level order. Visit both phases for
every window in this case. The row has C value channels followed by one mass channel.
Use physical strides, exclude token and digit padding and count the mass contribution
once across channel slices. A scan holds its plan through the final dependent access.
The numerical workspace is empty, with alignment one, for every nonnegative allowance.

For window exit adjoint A and token value v compute the leaf derivative A[v,1].
For each active writer digit sum this derivative times all other writer factors.
Mask destinations by exact structural membership, including supported zeros. Compute
the value gradient by contracting the complete writer weight with the value columns
of A. Keep the same token owner across both contractions. Sum over all leaf boxes.
Do not multiply the value gradient by the number of read terms.

The deposit adds each read product times the same signed numerator and denominator
seeds to A. Use the same BF16 coefficient panel for both. The signed selector has
two columns per bank and one eight-column result per destination. Persist both
halves until publication or boundary export. Only the first channel slice stores
mass. Term order within a window is fixed for each destination.

## Arithmetic and comparison

The [precision contract](../../precision/formats.md#scale-range) also applies to the
signed operands. A finite FP32 numerator or denominator seed or adjoint channel
near the limit may overflow a BF16 conversion. Use ordinary rounding without
saturation. Keep the adjoint mass in FP32 at publication. All boundary loads and
stores are FP32. Normalize the writer before narrowing the value operand.

Use each output slot's sum of absolute contributions. Start from the absolute terminal
adjoint and add the absolute seeds weighted by each read product. Contract this
magnitude with absolute values and a unit mass for writer gradients, and with writer
weights on channels alone for value gradients. Exclude inactive targets and padding.
For T physical tokens, G read terms, D levels, s channels per slice, N aligned leaves
and width L of the target level, let u = 2⁻²⁴ and b = 2⁻⁸. Use the same finite
normal arithmetic and [tensor-step assumptions](../carry.md#oracle-rule) as forward.

    F = (1+b)³ (1+u)^(2D+1) (1+2u)^(GT/16)
    W = F (1+b) (1+2u)^(s/16) (1+u)^(1+4(D−1)+30+ceil(C/s)N/L)
    V = F (1+b)² (1+2u)^(min(N,32768/s)/16) (1+u)^(4D+N/16)

F covers both coefficient rounds, one signed seed conversion, the scale and digit
product, the mass merge and each packet update. W adds image rounding, channel
steps, mass addition, products of other digits, two local sums and cross-box adds.
V adds image and writer rounding, leaf steps, the weight product and one addition
per contributing tile. For factor X equal to F, W or V apply (X−1+r)/(1−r) to the
magnitude. Use r = n 2⁻⁵³/(1−n 2⁻⁵³) with n = 2(GT+N)+4s+128 for FP64 reference and
magnitude sums. A zero magnitude requires an exact zero.

## Irreducible work

The [registered draws](../carry_backward_read/blackwell.md#irreducible-work) share the
same U, G, C, N, P, A and B dimensions. The descending scan deposits A rows per term
and contracts B writer rows. In full support the operand reads per writer are
A(G(P+4D)+4(C+1)) bytes for deposits and B(P+4D+2C) bytes for contractions.
The input mask and density bytes are in the [plan](../carry_backward_plan/blackwell.md#irreducible-work).
There are B times the sum of logical widths writer targets per writer. Each sums
the product of the other widths contributions. Each of BC value targets sums N
leaves. Factoring the read sum first gives 2UN((A+B)(C+1)+BC) scalar FLOPs for the
contractions, plus AN(G−1) read additions per writer. The timing calls have no
boundary traffic.

## Why

The adjoint at a window exit already represents all later queries. Publishing it before
the first update prevents a window from differentiating its own writes twice. Independent
signed selector halves preserve different token weights in a packed coefficient line.
