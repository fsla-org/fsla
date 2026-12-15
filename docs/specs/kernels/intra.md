---
id: kernels/intra
spec: The intra is the within-window term, its own kernel launched dependent on the carry on one stream, adding into the carry's fp32 output plane.
applies-to:
  - "fsla/ops/intra.py"
  - "csrc/fsla/src/intra/**"
  - "fsla/ops/readout.py"
  - "csrc/fsla/src/readout/**"
---
## What

The causal term inside a window over the bundle: per tile pair each level's Gram accumulates exactly over its u8 digits
(<a id="exact-grams"></a>integer u8 MMAs on Hopper and B200 at the full INT8 rate; the form chosen per card where the primitive is defined), the
levels multiply in fp32, and the value product follows in bf16 against fp32 sums. The `[W x W]` matrix is never
materialized. It reads no state. Its ruled form:

- <a id="own-kernel"></a>ITS OWN KERNEL, AFTER THE PRODUCER, LAUNCHED DEPENDENT ON THE CARRY ON ONE STREAM (programmatic dependent
  launch): the call's launches are the planning launch, the carry
  dependent on it, the intra dependent on the carry and the readout after them ([readout](#readout)), in that order on
  the caller's stream with nothing between them (`fsla/ops/prefill.py`). Every carry CTA lets the intra launch at its entry, so the intra's CTAs start once every carry CTA
  has started, on the SMs the carry leaves, and wait on no grid: the intra reads nothing the carry writes, its sums
  reductions into the planes beside the carry's (`fsla.ops.intra.intra`'s `dependent`). Never two literal streams: a second
  stream would let the intra start during the planning launch and take SMs the carry needs. The prefill is never timed
  serially (the intra after the carry): the overlap is built and free, so what it buys is not measured. The intra launched
  alone (its oracle and its perf row) is launched without `dependent`.
- <a id="whole-width"></a>THE WHOLE VALUE WIDTH IN ONE CTA: up to 128 channels as one or two 64-channel slices, never carved across CTAs, so the
  level products are computed once; the value step's N is the call's channels rounded up to the granule of 8.
- <a id="same-plane"></a>THE SAME FP32 PLANES AS THE CARRY. Each token and term has one numerator and one mass.
  Both kernels omit the term factor and add only to the row for that term.
- The intra loads the write rows once for the G products. Tied levels are materialized copies.
- THE LEVELS TILE-MAJOR, THE VALUES TOKEN-MAJOR, the values raw bf16, the den a ones column beside the values in the value
  product.
- A CONSTANT COST IS LAWFUL, and the masks are a suggestion: the intra reads no mask and no density for its sums.

<a id="contract"></a>THE KERNEL'S CONTRACT (`fsla.ops.intra.intra`): it adds into planes its caller holds (the
carry's, or zeroed ones), from the bundle's tile-major rows, the write side's head-major scales and the raw values. It takes depth 1 to 4,
every level a power of two from 16 to 256 digits, the caller's `d_v` of whole 8-channel pieces up to 128 -- its values read
and its sums added at stride `d_v`, a brick past `d_v` never copied and a channel group past it never added
([true d_v](../interface/two-contracts.md#true-d-v)) -- and any `G`; it refuses every other form by name before any launch. Its sums leave
each term's factor (its read scales' product) out, as the carry's do: the readout applies it ([readout](#readout)). An ARM
is its tile, the stored width (`d_v` to its 32-channel group, inside the CTA), and the window (`csrc/fsla/src/intra/arms.bzl`, one unit an arm), the one the intra's matcher picks from the
call's prefill descriptor ([descriptors](../interface/descriptors.md)); the depth, the widths and `G` are run time.

<a id="tolerances"></a>THE COMPOSED PREFILL'S TOLERANCES are ruled, derived from its arithmetic (`tests/oracle/tolerances.py`,
graded per slot against the fp64 recurrence on the bundle's own operands in the prefill op's oracle pair, `hardware/kernels/prefill/tests/oracle_pair.py`):
E is the larger of the intra and [carry](carry.md#oracle-rule) magnitude bounds for the disjoint sums.
For the cell’s own G terms, the products and fp32 additions contribute `gamma = G u / (1 - G u)` with u = 2^-24.
Both joint sums have magnitude error bounded by `delta_G = E + gamma (1 + E)`.
The readout divides once by joint mass plus epsilon. With `A = (M + |y| den) / (den + eps)`,
M the sum on absolute operands and den the joint mass, the quotient contributes at most
`delta_G / (1 - delta_G) A`. Finish rounding contributes `beta = 2^-8 + 2^-21` of the computed quotient.
Thus `PREFILL_READOUT` allows `(1+beta) delta_G / (1-delta_G) A + beta |y|`, including cold reads.
An incoming numerator allowance U adds `(1+beta) U / ((1-delta_G)(den + eps))`.
`PREFILL_STATE` uses the carry exit bound including two s24 quanta.

<a id="readout"></a>THE READOUT IS ONE SMALL FINAL KERNEL, launched after the intra on the same stream (`fsla.ops.readout`,
`csrc/fsla/src/readout/`). For token t and write head w, the kernel reads all G rows h = w G + g of the completed planes.
Each row includes both inter and intra contributions. The kernel applies the term factor r_g once to their sum.

    N = sum_g r_g num_g
    D = sum_g r_g den_g
    y = N / (D + eps)

One zero term leaves every other contribution intact. When all factors vanish the numerator is zero and
the divisor is eps. G = 1 uses the same arithmetic. The kernel writes [one bf16 output](../interface/op.md#bf16-output)
per write head. No intermediate normalized term vectors are formed.

- A CTA owns one write head's tile of 64 tokens. The grid steps write heads innermost within each token tile.
  The CTA's 256 threads step the tile, each thread handling eight channels of a token per step. It loads two
  16-byte lines of `num` per term and stores one 16-byte line of `y` for the head. The value width is the caller's `d_v`, a multiple
  of 8 ([true d_v](../interface/two-contracts.md#true-d-v)). G is a runtime count. An ARM is the levels the prefill's descriptors
  reach for the readout, 1 to 4 (`csrc/fsla/src/readout/arms.bzl`, one unit an arm), the term factor's product unrolled.
- The readout multiplies each term's scales in level order. It multiplies the term's numerator and mass
  by that product and sums each plane in increasing g order. It adds eps once to D, takes the fp32
  reciprocal approximation and refines it with one Newton step. It multiplies N by the refined reciprocal
  and stores the result in bf16. The readout's oracle pair (`csrc/fsla/src/readout/tests/oracle_pair.py`)
  requires bit equality with the host model `fsla.ops.readout.model`.
- LAUNCHED PLAINLY, in the stream's order: the intra waits on no grid, so its grid's end does not mark the carry's, and
  the planes are whole only once both are done.
- Its logical payload per token and write head at depth L is 4 G (d_v + 1 + L) bytes in for the planes
  and scales, and 2 d_v bytes out. Its HBM floor is summed with the planning launch's and the classed launch's of the
  carry and the intra into the call's. A per-tile last-finisher division
  in the intra replaces it only if it shows as a real share of the call.

## Why

Blake (2026-12-15): "Per-cell read_terms".

Blake (2026-12-15): "Yes, one vector per write head" and "per head for simplicity, knowing we may be able to optimize later".

Blake (2026-11-13): "So overlap at sm level ... Ok"; the whole value width in one CTA, "Yes"; the shared plane, "ok"; "1. suggestion"; (2026-10-15) "we can also do grouped
queue attention, there is no reason we can't, the kernel just needs to support it"; (2026-09-30) "It's ok for intra to be
a constant cost for sparse and dense, as long as it's low"; (2026-11-13) "The layout should follow the optimal access
patterns."

Blake (2026-12-02), on the readout as its own kernel after the intra: "One small final kernel" is ok; on the term
factor left out of every kernel's sums: "leave it out of the math for now i guess, in the future if we add non normalized
we might need to change, but for now finre".

Blake (2026-12-02): "start it after the carry, but like in a cuda stream way, so if carry doesnt need all SMs, intra can run
immediately". Asked whether programmatic
dependent launch on one stream, not two literal streams, is the reading: "ok". The 11-13 "start with after carry to see it's
impact" (timing the prefill both ways) is amended: "ok but if the overlap is free its not worth bothering with that". The prefill's
tolerances, T250's derived rules: "ok".
