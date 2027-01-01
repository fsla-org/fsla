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
(<a id="exact-grams"></a>integer u8 MMAs at the full INT8 rate, or, in a call whose every level has 16 digits, BF16 MMAs over digits widened exactly; the form chosen per card where the primitive is defined), the
levels multiply in fp32, and the value product follows in bf16 against fp32 sums. The `[W x W]` matrix is never
materialized. It reads no state. Its ruled form:

- <a id="own-kernel"></a>ITS OWN KERNEL, AFTER THE PRODUCER, LAUNCHED DEPENDENT ON THE CARRY ON ONE STREAM (programmatic dependent
  launch): the call's launches are the planning launch, the carry
  dependent on it, the intra dependent on the carry and the readout after them ([readout](#readout)), in that order on
  the caller's stream with nothing between them (`fsla/ops/prefill.py`). Each carry CTA signals at entry.
  Once all have signaled, intra can start on the SMs the carry leaves. Intra consumes no carry results.
  Both grids add to the same planes with atomic reductions. Intra waits for carry at exit, after its
  own reductions, as required by the [PTX dependent launch contract](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-griddepcontrol).
  A second stream would let intra start during planning and take SMs the carry needs. Composed prefill
  uses the dependent launch. Standalone intra runs without `dependent` and has no prerequisite grid.
- <a id="whole-width"></a>THE WHOLE VALUE WIDTH IN ONE CTA: up to 128 channels as one or two 64-channel slices, never carved across CTAs, so the
  level products are computed once; the value step's N is the arm's stored width plus eight mass columns.
- <a id="same-plane"></a>THE SAME FP32 PLANES AS THE CARRY. The contiguous numerator is `[B, H_w, T, d_v]`
  and the mass is `[B, H_w, T]`. Each token and write head has one numerator and one mass.
  Both kernels weight partials before reduction. Intra adds at most one contribution per term and output slot.
- The intra loads a write tile once per group of read terms. Tied levels are materialized copies.
- Routing digits are contiguous within each token row. Values are token-major raw bf16. The value product
  includes a column of ones for the mass.
- A CONSTANT COST IS LAWFUL, and the masks are a suggestion: the intra reads no mask and no density for its sums.

<a id="contract"></a>THE KERNEL'S CONTRACT (`fsla.ops.intra.intra`): it adds into planes its caller holds (the
carry's, or zeroed ones), from the bundle's [contiguous rows](../interface/bundle.md#contiguous-rows), the prepared writer and read products and the raw values.
The call covers whole 64-token tiles including prefill padding. Each level supplies contiguous u8
`[B, P, T, W]` digits at its aligned width W and physical token count T. P is H_w for writes and
H_w × G for reads, with read term varying fastest. Both digit bases must be 128-byte aligned after
any view offset. Other operands retain 16-byte alignment.
Each output plane must be disjoint from the other plane and every input. Binding checks the original level scales
even when the caller supplies prepared products. The native entry checks those products and all other launch operands
for overlapping output byte ranges before launch. The intra has no stamp rows, so on a stamped call it adds only
in the play pass.

Intra accepts one to four levels, each a power of two from 16 to 256 digits, and whole 8-channel pieces
through 128 channels. It reads values and adds sums at the caller's stride `d_v`, accessing only live channels
([true d_v](../interface/two-contracts.md#true-d-v)). Standalone intra accepts any positive `G` for which
B × H_w × G × T fits a signed 32-bit row index. Composed prefill takes at most 16 terms per write head.
Intra applies each term's read scale product once before adding it to the shared sum. An ARM
is its tile, the stored width (`d_v` to its 32-channel group, inside the CTA), the depth, the digits of the widest level (16 to 256) and the window (`csrc/fsla/src/intra/blackwell/arms.bzl`, one unit an arm), the one the intra's matcher picks from the
call's prefill descriptor ([descriptors](../interface/descriptors.md)); the widths and `G` are run time.

**Intermediate range.** The relative rounding bound below assumes nonzero coefficients stay
in the normal bf16 range and intermediate fp32 operations stay in range. Intra rounds the
coefficient to bf16 before multiplying by V. For a single matching one-hot level with read
and write scales both 2⁻⁷⁰, the exact coefficient is 2⁻¹⁴⁰. It rounds to zero. A value of
2¹⁰⁰ therefore contributes zero to the numerator even though the exact contribution is 2⁻⁴⁰.
The allowance for final output rounding cannot recover that contribution.

In backward, the fp32 dot product in `r × dot(dy, V) + d_den` must fit before rescaling.
For an isolated pair with one active channel, `dy = 2¹²⁰`, `V = 2¹⁰`, `r = 2⁻¹⁰` and
`d_den = 0`, the dot product overflows at 2¹³⁰ even though the exact derivative is 2¹²⁰.

<a id="tolerances"></a>THE COMPOSED PREFILL'S TOLERANCES are ruled, derived from its arithmetic (`tests/oracle/tolerances.py`,
graded per slot against the fp64 recurrence on the bundle's own operands in the prefill op's oracle pair, `hardware/kernels/prefill/tests/oracle_pair.py`):
Let P be the [carry](carry.md#oracle-rule) partial factor `S (1+b) R (1+2u)^L (1+u)`, with L = 4096.
Each term group takes at most 4096 / 16 = 256 sequential value steps per row. With at most 16 terms,
even one group per term gives at most 4096 steps. Allowing up to 15 additions within a group as well,
the intra partial has factor at most 1 + 2^-7. This bound covers the composed range of G.
At most G(L+1) contributions reach one slot in
any order. The first addition into zero is exact. Thus for each cell the relative magnitude
allowance is `delta_G = max(P, 1 + 2^-7) (1+u)^(G(L+1)-1) - 1`.
The readout divides once by joint mass plus epsilon. With `A = (M + |y| den) / (den + eps)`,
M the sum on absolute operands and den the joint mass, let U be the incoming numerator allowance
divided by `den + eps`. The quotient error is bounded by `B = (delta_G A + U) / (1 - delta_G)`.
With `X = |y| + B`, the magnitude bound before finish rounding, `PREFILL_READOUT` allows
`B + 2^-21 X + bf16_rounding(X)`. The last term is zero at X = 0 and otherwise
`max(2^-8 X, 2^-134)`, half a subnormal step at the smallest magnitudes. This assumes rounding to
nearest with gradual underflow and no overflow. Cold reads with zero magnitude and no incoming error
still require exact zero.
`PREFILL_STATE` uses the carry exit bound including two s24 quanta.

<a id="readout"></a>THE READOUT IS ONE SMALL FINAL KERNEL, launched after the intra on the same stream (`fsla.ops.readout`,
`csrc/fsla/src/readout/`). For token t and write head w, the kernel reads one joint row.
Each row already includes both inter and intra contributions from all G terms.

    inv = reciprocal(den + eps)
    y = num * inv

The arithmetic is fp32, `y` rounded once to bf16. One zero term leaves every other contribution intact. When all factors
vanish the numerator is zero and the divisor is eps. G = 1 uses the same arithmetic. The kernel writes [one bf16 output](../interface/op.md#bf16-output)
per write head. No intermediate normalized term vectors are formed.

Readout loads `num[b, w, t, :]` and `den[b, w, t]` and writes the normalized row to the caller's
bf16 `y[b, t, w, :]` in the same launch for each logical token. The value width is the caller's `d_v`, a multiple of 8 ([true d_v](../interface/two-contracts.md#true-d-v)).
The joint planes still cover whole tiles. The destination can omit padding in the last tile and
can be a regular view of a larger token-major tensor as specified in the [readout contract](readout/blackwell.md).
Intra waits for carry before exiting. Readout follows intra in ordinary stream order and reads the
completed planes. Its oracle is `tests.oracle.readout.model`, the
definition above on the host (`csrc/fsla/src/readout/tests/oracle_pair.py`); the composed prefill is graded against the fp64
recurrence ([tolerances](#tolerances)).

## Why

Blake (2026-12-17): "Migrate to precomputed scales and a joint plane, including the affected callers and specs".

Blake (2026-12-15): "Per-cell read_terms".

Blake (2026-12-19), on the value step's N as the arm's stored width plus eight mass columns, this page changed where
following the value width at run time buys no cell that is timed: "in fine to change docs if it buys things"; "2 ok".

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
