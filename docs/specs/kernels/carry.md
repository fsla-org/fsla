---
id: kernels/carry
spec: The carry computes the inter-window term: per window, the readout of the state as of the window's start, then the fold of the window's writes, a CTA owning a box of leaves of one batch-head for the whole call.
applies-to:
  - "csrc/fsla/src/carry/**"
  - "fsla/ops/carry.py"
---
## What

A window at a time, global to every CTA: THE READOUT of the state as of the window's start by the window's terms into
`num` and `den`, then THE FOLD of the window's writes into the state. A CTA owns a BOX of one batch and write
head's leaves for the whole call. All G terms use the same state image. Increasing G introduces
no leaf groups and no additional folds. Each side has its own loop order over the levels, by its own densities.
The fold uses write densities and the readout uses read densities. The
carry is an op of its own ([op](../interface/op.md)): its operands, its outputs and its refusals are its op module's
(`fsla/ops/carry.py`), and an implementation for an architecture's family is `csrc/fsla/src/carry/<family>/`
([families](families.md)). No family's is built.

<a id="cost-model"></a>THE BOX is chosen by ONE COST MODEL, the carve's: the carry's work on a box priced by warpline at the
card's facts ([planning launch](planning-launch.md)). A box takes the card's
whole budget; a smaller box -- fewer leaves, or fewer value channels a CTA -- is the last resort of fitting a call on a card,
a gradual degradation, never a cliff ([degrade smoothly](../../rules/kernels/degrade-smoothly.md)).

<a id="skipping"></a>SKIPPING is in a side's loop over the box's tiles alone: a tile no live write or read term reaches is not
stepped, and a tile that is stepped is stepped whole.

<a id="the-stamps"></a>THE STAMPS ([stamps](../measurement/stamps.md)): in the stamped variant each warp stamps the CTA's
prologue, its role's phase after the plan is read and, inside the phase, in the call's middle windows (a record of every window
is too heavy to store), a window at a time, its regions, waits and arrivals. The sites, names and barriers are the
implementation's stamps header's.

<a id="expansion-form"></a>THE EXPANSION is one form at every depth. A COEFFICIENT is a token's bytes on its leaf's digits times
its rows' scales (a write row's; a read row's are left out: the readout applies the term factor,
[readout](intra.md#readout)) times the DIGITS' UNIT `255^-D` (the rows unit-max, a digit `1 / 255` of its row's scale,
[operands](../interface/operands.md); the host forms it to the call's depth, rounded to fp32 once), formed in fp32 and
narrowed to bf16 once. So every write coefficient, the state and its mass are in the operands' units, the units the entry's
state is loaded in, and `num` and `den` are in them over the term factor.
Carry and intra both add to fp32 planes indexed by term `h = w G + g`. The shapes are
`[B, T, H_w G, d_v]` for `num` and `[B, T, H_w G]` for `den`. The readout weights both planes per term
and forms one ratio per write head.

<a id="oracle-rule"></a>THE ORACLE'S RULE, derived from the arithmetic as built, not measured, and ruled
(`tests/oracle/tolerances.py`'s `CARRY_NUM`, `CARRY_DEN` and `CARRY_STATE`). Each output, against the fp64 inter term on the
bundle's own dequantized operands, is off by at most a share of its OPERAND MAGNITUDE: the same inter term on `|v|` and the
entry's `|S|` (`tests/oracle/cells.py`'s `carry_rule_cells`), every weight being a nonnegative product of levels. In
units of `u = 2^-24`, one fp32 rounding, and `2^-8`, one bf16 round to nearest, at depth `D` up to 4:

- A COEFFICIENT, either side, is bytes (exact) times an fp32 factor, narrowed to bf16 once. A writer's is its batch
  level's byte times its token's factor by one fused multiply-add (one rounding), the factor its scales' product (`D - 1`
  roundings) times the digits' unit (itself rounded once: two more) times its other levels' bytes (two as an integer
  product by one fused multiply-add, one; a third multiplied in, one more): `D + 4` at most. A read term's is its batch level's byte times its FACTOR by one fused multiply-add, the factor the digits' unit times its other
  levels' bytes (two as an integer product by one fused multiply-add, a third multiplied in): four roundings at most. Either is within
  `2^-8 + 20 u` of the reference's product of levels (each level `byte / 255 x scale` in fp32, two roundings; a read term's over the term
  factor, the comparison's fp32 product of it, `D - 1`, counted in the `20 u`). A value is bf16 and a tensor step's
  products are exact.
- THE FOLD: the entry loads exactly (an s24 mantissa times a power of two). A step takes 16 of a (tile, window)'s listed
  tokens, the supply compacting 64 a slot, so an accumulator takes at most `W / 16` steps a window, `T / 16` a call; each
  leaves it within one unit in the last place (`2^-23`, a truncation) of its running magnitude. A leaf-channel of the
  state is within `2^-8 + 20 u + (T / 16) 2^-23` of its magnitude, and the mass (the den step's sum of the same bf16
  coefficients, a step leaving it within one unit in the last place as a value's; at the 32-channel share their fp32 sum, four
  adds a step and two across the row's threads) within `2^-8 + 20 u + (T / 16) 2^-23`.
- THE IMAGE and the den plane round it to bf16 once: `2^-8`.
- THE READOUT: the read coefficient (`2^-8 + 20 u`), then a step per 16 of a read tile's leaves and one fp32 add a tile
  at the output line, at most `N / 16` of each over the state's `N` leaves, every box's: `(N / 16) 3 u`.

So `num` and `den` take three bf16 roundings and their sums, `3 2^-8 + 60 u + (T / 16) 2^-23 + (N / 16) 3 u` and the
products' second order (under `2^-14`): under `2^-6` (`CARRY_MAGNITUDE`) of their magnitudes for `T <= 2^18` tokens and
`N <= 2^16` leaves, where the fp32 sums are `2^-9 + 3 2^-12 = 11 2^-12` (`5 2^-12` at `T = N = 2^16`) and the whole
`0.014454`. This sum term is the composed prefill's too ([its tolerances](intra.md#tolerances)). The exit state takes one bf16 rounding and the fold's sums, `2^-8 + 24 u + (T / 16) 2^-23`: under
`2^-7` (`CARRY_STATE_MAGNITUDE`) of its magnitude for `T <= 2^18`. Its store rounds each leaf-channel once at the group's
exponent from the fp32 group maximum, within the oracle state's s24 quantum `q` (the kernel's quantum is at most `2 q`
where the maximum crosses a power of two), charged `2 q` as the decode's state is; the mass is stored fp32. The prefill
hands back this state, so its rule's share is the same. ASSUMED, and what the device margins (`--oracle-margins`) test: a
tensor step sums its 16 exact products and its accumulator within one unit of the fp32 result.

## Why

Blake (2026-12-15): "per head for simplicity, knowing we may be able to optimize later".

Blake (2026-11-29): "we need to drop the concept of groups"; (2026-11-25) "Obviously each side has its own loop order";
(2026-11-15) "we want to hit the floor of the current design's hardware when perfectly overlapped, as close as possible".

Blake (2026-11-29), on one cost model: "that sounds good to me, and the floor tests also keep us honest and ensure our model is
actually accurate, which makes the carve work better".

Blake (2026-11-12), on the box: "we can adjust the box to fix the card as a last resort when we cant reduce depth anymore. it
will hurt, but its a literal gradual degredation, just like we said we wanted"; (2026-11-29) "to be clear, reducing leafs *
d_V per cta should be a last resort of fitting our kernel on a device".

Blake (2026-12-02), on the oracle's rule, derived values taken as ruled: "just take my preapproval here, ill ask about them
later if i care".
