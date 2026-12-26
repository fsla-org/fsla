---
id: kernels/carry
spec: The carry computes the inter-window term: per window, the readout of the state as of the window's start, then the fold of the window's writes, a CTA pair owning a box of leaves of one batch-head for the whole call.
applies-to:
  - "csrc/fsla/src/carry/**"
  - "fsla/ops/carry.py"
---
## What

A window at a time, global to every CTA: THE READOUT of the state as of the window's start by the window's terms into
`num` and `den`, then THE FOLD of the window's writes into the state. A CTA pair owns a box of one batch and write
head's leaves for the whole call. Without entry state it starts at zero and loads nothing. Without exit state it stores nothing.
All G terms use the same state image. Increasing G introduces
no leaf groups and no additional folds. Each side has its own loop order over the levels, by its own densities.
The fold uses write densities and the readout uses read densities. The
carry is an op of its own ([op](../interface/op.md)): its operands, its outputs and its refusals are its op module's
(`fsla/ops/carry.py`), and an implementation for an architecture's family is `csrc/fsla/src/carry/<family>/`
([families](families.md)). The Blackwell planner runs independently. Until numerical carry is built, its public call raises
`KernelNotBuilt` before changing state. A caller that only needs the final state supplies the output
state plane to the same carry call and discards the numerator and denominator.

<a id="cost-model"></a>THE BOX is chosen once per call by the [planning launch](planning-launch.md). Its policy balances
reuse on both sides, then selects each side's dense execution tile within the box. The carry consumes that record.
The [Blackwell design](carry/blackwell.md) specifies the ownership and handoffs. A box takes the card's
whole budget; a smaller box -- fewer leaves, or fewer value channels a CTA -- is the last resort of fitting a call on a card,
a gradual degradation, never a cliff ([degrade smoothly](../../rules/kernels/degrade-smoothly.md)).

<a id="skipping"></a>SKIPPING is in a side's loop over the box's tiles alone: a tile no live write or read term reaches is not
stepped, and a tile that is stepped is stepped whole.

<a id="the-stamps"></a>THE STAMPS ([stamps](../measurement/stamps.md)): in the stamped variant each warp stamps the CTA's
prologue, its role's phase after the plan is read and, inside the phase, in the call's middle windows (a record of every window
is too heavy to store), a window at a time, its regions, waits and arrivals. The sites, names and barriers are the
implementation's stamps header's.

<a id="expansion-form"></a>THE EXPANSION uses one form at every depth D. The host rounds the [digits' unit](../interface/operands.md)
`255^-D` once to fp32. Before launch, multiply this unit by each writer scale in level order in fp32. Separately form
the product of the D read scales for each term. Fold starts with the writer product and readout
with the unscaled unit. The kernel multiplies each by the D−1 bytes
outside the batch level on either side, in fp32. It rounds that factor to bf16. Each batch byte is an integer
from 0 to 255 and is exact in bf16. A packed bf16 multiply rounds each byte times its factor to bf16.
Both channel shares append a group of eight mass columns to the fold value step, so the same coefficients feed
values and mass. The first mass column is live. The entry and exit state use the operands' units.
Each read stripe multiplies its fp32 numerator and mass by the term product once, before addition.
Carry and intra add into the same contiguous head-major fp32 planes, numerator `[B, H_w, T, d_v]`
and mass `[B, H_w, T]`. Values stay token-major.
[Readout](intra.md#readout) normalizes once. The error model assumes that products, scaled
partials and intermediate sums remain in range, including before cancellation.

<a id="oracle-rule"></a>THE ORACLE'S RULE compares each slot to the fp64 inter term on the bundle's own
dequantized operands. Its operand magnitude is the same sum on absolute values and absolute entry
state, since the weights are nonnegative. This also bounds partial sums when signs cancel.
`tests/oracle/cells.py`'s `carry_rule_cells` forms those magnitudes. `tests/oracle/tolerances.py`'s
`CARRY_NUM`, `CARRY_DEN` and `CARRY_STATE` multiply them by the
following bounds for D ≤ 4, T ≤ 2^18 tokens and N ≤ 2^16 leaves. Write u = 2^-24 and b = 2^-8.

- A writer has one fp32 rounding for the unit, D for the scales and D−1 for other digits. The term
  has one for the unit, D−1 for digits and D−1 for the precomputed read scale product.
  Reference dequantization divides each byte by 255 and multiplies by the scale in fp32. The bound charges up to
  eight roundings in the reference denominator. The two bf16 roundings give factors
  `W = (1+b)^2 (1+u)^8 / (1-u)^8` and `R = (1+b)^2 (1+u)^7 / (1-u)^8`.
  The larger coefficient error W−1 is about 0.007829. Zero weights remain zero.
- An s24 mantissa times its power of two loads exactly. The products of bf16 operands are exact in fp32.
  The bound assumes each tensor step accumulates 16 products and its previous result within one fp32 ulp of
  their running magnitude. Full and partial writer batches use at most T/16 steps per leaf, since
  each window and maximum batch is a multiple of 16. Both mass and channels therefore have factor
  `S = W (1+2u)^(2^18/16)`. The exit rule `CARRY_STATE` uses S−1, about 0.0097991, plus the store
  allowance of two oracle s24 quanta for channels. Mass stays fp32.
- Publication rounds once to bf16. A partial sees at most L = 2^16/16 read steps and one
  multiply by the term product. At most G L partials land in a joint row. Adding the first to
  zero is exact. At the cell's G, `CARRY_NUM` and `CARRY_DEN` thus allow
  `S (1+b) R (1+2u)^L (1+u)^(G L) - 1` of the joint operand magnitude. G = 1 gives about
  0.0224284. The [composed comparison](intra.md#tolerances) includes intra contributions.

## Why

Blake (2026-12-17): "Migrate to precomputed scales and a joint plane, including the affected callers and specs".

Blake (2026-12-15): "per head for simplicity, knowing we may be able to optimize later".

Blake (2026-11-29): "we need to drop the concept of groups"; (2026-11-25) "Obviously each side has its own loop order";
(2026-11-15) "we want to hit the floor of the current design's hardware when perfectly overlapped, as close as possible".

Blake (2026-12-13): "So then you are still picking execution tile after box right. Its just you are picking box by balancing sides".

Blake (2026-11-12), on the box: "we can adjust the box to fix the card as a last resort when we cant reduce depth anymore. it
will hurt, but its a literal gradual degredation, just like we said we wanted"; (2026-11-29) "to be clear, reducing leafs *
d_V per cta should be a last resort of fitting our kernel on a device".

Blake (2026-12-02), on the oracle's rule, derived values taken as ruled: "just take my preapproval here, ill ask about them
later if i care".

Blake (2026-12-13): "why would i care about fp32 here? where did this ruling come from? how much worse overall quality to expect"

Blake (2026-12-13): "waht should i tell codex to chagne it"

Blake (2026-12-13): "that smy preference too"
