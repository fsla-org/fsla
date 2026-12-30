---
id: kernels/carry
spec: Each window reads its entry state and adds its writes to form the next window's entry state. A CTA owns a leaf box and a channel slice for the whole call.
applies-to:
  - "csrc/fsla/src/carry/**"
  - "csrc/fsla/src/common/carry/**"
  - "fsla/ops/carry.py"
---
## What

Readout uses the state at the window's start to contribute to `num` and `den`. Fold adds the
window's prepared writer contributions to that state. The contributions within each sum may
accumulate in any order that meets the FP32 precision and oracle bounds. The order can affect
rounding. Each contribution must appear exactly once.

Windows identify state versions. Work may overlap across phases and windows. Preserve each
entry value for its readers before modifying it, and finish all contributions to a value
before exposing its next version. Wait at the first operation that needs that value or
requires exclusive use of its storage. A CTA owns one write head's leaf box and a channel slice for the whole call. Without entry state it starts at zero and loads nothing. Without exit state it stores nothing.
All G terms use the same state image. Increasing G introduces
no leaf groups and no additional folds. Each side has its own loop order over the levels, by its own densities.
The fold uses write densities and the readout uses read densities. The
carry is an op of its own ([op](../interface/op.md)): its operands, its outputs and its refusals are its op module's
(`fsla/ops/carry.py`), and an implementation for an architecture's family is `csrc/fsla/src/carry/<family>/`
([families](families.md)). The Blackwell entry validates all operands before launching the planner and its dependent carry.
A state update may use the same plane at both edges. Two distinct planes must be disjoint. A caller that only needs the final state supplies the output
state plane to the same carry call and discards the numerator and denominator.

<a id="cost-model"></a>THE BOXES are chosen per writer at each call by the [planning launch](planning-launch.md). Its policy balances
reuse on both sides and selects each side's dense execution tile within its box. The fold
partition owns persistent state. The read partition consumes a separate image of precisely the same leaves.
A group can redistribute that image across CTAs of the same writer and channel slice. The carry consumes that record.
The [Blackwell design](carry/blackwell.md) specifies the ownership and handoffs. A box takes the card's
whole budget; a smaller box -- fewer leaves, or fewer value channels a CTA -- is the last resort of fitting a call on a card,
a gradual degradation, never a cliff ([degrade smoothly](../../rules/kernels/degrade-smoothly.md)).

<a id="skipping"></a>SKIPPING is in a side's loop over the box's tiles alone: a tile no live write or read term reaches is not
stepped, and a tile that is stepped is stepped whole.

<a id="the-stamps"></a>Follow the [shared stamping contract](../measurement/stamps.md).
The planner has its own launch and phase marks. Every descriptor selects the same unstamped
numerical carry for its geometry. Only the planning launch contributes rows to a stamped call.

<a id="expansion-form"></a>THE EXPANSION uses one form at every depth D. The host rounds the [digits' unit](../interface/operands.md)
`255^-D` once to fp32. Before launch, multiply this unit by each writer scale in level order in fp32. Separately form
the product of the D read scales for each term. Fold starts with the writer product and readout
with the unscaled unit. The kernel multiplies each by the D−1 bytes
outside the batch level on either side, in fp32. It rounds that factor to bf16. Each batch byte is an integer
from 0 to 255 and is exact in bf16. A packed bf16 multiply rounds each byte times its factor to bf16.
The same coefficients feed values and mass. Only channel slice zero computes mass. Each active
leaf receives one mass update per contributing writer, independent of the number of slices.
The entry and exit state use the operands' units.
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

These limits bound the error derivation. The launch can admit larger shapes. With G terms,
N aligned leaves and read tile volume R, up to G × N / R partials can reach a single FP32
output element. A mask can reduce that count. A longer sequence does not by itself increase
the number of read partials per output element. When a partial falls below half the spacing
of the running sum, it can round away. Numerator and mass can lose different fractions.
For example, adding 16 repeatedly in FP32 stops changing the sum at 2^28. Smaller additions
can be lost earlier in a sum of unequal terms. The bounds below do not certify larger shapes.

- A writer has one fp32 rounding for the unit, D for the scales and D−1 for other digits. The term
  has one for the unit, D−1 for digits and D−1 for the precomputed read scale product.
  Reference dequantization divides each byte by 255 and multiplies by the scale in fp32. The bound charges up to
  eight roundings in the reference denominator. The two bf16 roundings give factors
  `W = (1+b)^2 (1+u)^8 / (1-u)^8` and `R = (1+b)^2 (1+u)^7 / (1-u)^8`.
  The larger coefficient error W−1 is about 0.007829. Zero weights remain zero.
- An s24 mantissa times its power of two loads exactly. The products of bf16 operands are exact in fp32.
  The bound assumes each tensor step accumulates 16 products and its previous result within one fp32 ulp of
  their running magnitude. Channels have at most T/16 updates per leaf for whole 16-token
  packets. The exit rule `CARRY_STATE` uses `S = W (1+2u)^(2^18/16)` for channels and mass,
  allowing S−1, about 0.0097991, plus two oracle s24 quanta for stored channels.
- Each mass cell has two persistent fp32 partials. Each receives at most one nonzero
  update per 16-token packet. Assume a tensor step with all products zero preserves
  the existing fp32 partial exactly.
  Only the first partial receives the entry mass. Each image and the exit state use
  one fp32 addition of the pair without feeding that rounded sum back into the fold.
  For each nonzero input in the normal bf16 range,
  the relative round-to-nearest error is at most b/(1+b). The largest relative error in a binade is at the
  first midpoint, one half spacing above its lower endpoint. Using this tighter
  bound for the two coefficient roundings covers the final addition. The mass
  factor is at most S × (1+u) × ((1+b/(1+b))/(1+b))², below S. This uses the same
  range and tensor-step assumptions as the channel bound.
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
