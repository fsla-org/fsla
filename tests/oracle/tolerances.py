"""THE NUMERIC BAND, stated ONCE for every tier that grades against the oracle.

The comparison basis is fixed by the arms, not by a file: the fp64 oracle
(`fsla.ops.naive.naive_fsla`) is the reference, the kernel arm stores bf16, and
the derived budget is therefore the **bf16 family bound**

    BF16_RTOL = 1e-2      (u_bf16 = 2^-8 = 3.9e-3 per requantization)

Every suite that compares a kernel launch to the oracle imports this number.
That is the point of the module: a tolerance restated per file is a tolerance
that can be widened in one file by somebody who did not have to say so in a
diff a reviewer of the numeric contract would read.

THE COMPARISON IS THE ORACLE'S OUTPUT AGAINST THE KERNEL'S, SLOT BY SLOT, and nothing else
(`fsla_devtools.compare.assert_slots_close`; Blake, 2026-12-02). What a slot may be off by is
each kernel's RULE (`Rule`, the form `fsla_devtools.compare` states), a function of the oracle's output and the
cell that returns, for every slot, a tuple of CLAUSES. A clause is an ``(atol, rtol)`` pair, either optional, and
a slot PASSES it when its absolute error is at most ``atol`` OR its relative error (to the
oracle's value) is at most ``rtol``: it may be off by ``max(rtol * |oracle|, atol)``, and a
clause with one bound set is just that bound. A slot must pass EVERY clause, so its allowance
is the smallest clause's; a slot whose allowance is zero must be exact, and a slot that is not
finite on either side fails. The test consumes the clauses blindly: no envelope, no second
oracle run, no derived term beside the rule. What a kernel's arithmetic or its upstream seam
declares reaches the rule through the CELL (`Cell`), which the rule reads.

Never a global max: the readout is a ratio whose denominator is accumulated write mass,
so the cold start's `|y|` exceeds the rest of the sequence by orders of magnitude.

MEASURED 2026-09-14 (`pytest --oracle-margins=<file>` records every comparison, the clause
each slot was bound by and the frontier the clauses are read off): one decode step's `y`
reads a random-signed entry state over up to 65536 leaves, so its terms cancel to about a
fortieth of their sizes, which is why its clauses are absolute caps and not relative ones.
The decode state is graded through the declared store (`fixtures.stored_step`), its clauses
measured under it on an H100, 2026-11-29 (see `DECODE_STATE`): worst 0.436 of its allowance.
The TEETH are planted on the kernels' own outputs (`fsla_devtools.compare.assert_planted_errors_fail`).
"""
from __future__ import annotations

import torch
from fsla_devtools.compare import Clause, Rule

#: The derived bf16 family budget. See the module docstring for the derivation.
BF16_RTOL = 1e-2

#: One bf16 rounding's largest relative error: a round to nearest moves an 8-significant-bit value by at most 2^-8
#: of itself, and keeping a float's HIGH HALF (a truncation) by at most two of them.
U_BF16 = 2.0 ** -8

#: THE PRODUCTION ENTMAX SOLVE'S RATIFIED TOLERANCES against the fp64 reference solve (values and their gradients),
#: and the stored bf16 levels' (`tests/integration/test_production_levels.py` states their derivation beside the seam).
#: Never loosened.
ENTMAX_RTOL, ENTMAX_ATOL = 2e-5, 2e-6
ENTMAX_GRAD_RTOL, ENTMAX_GRAD_ATOL = 5e-5, 5e-6
STORED_ROUTE_RTOL, STORED_ROUTE_ATOL = 4e-3, 2e-3


def _derive_projection(reference, cell):
    """The projection's declared class: a bf16-operand, fp32-accumulate, bf16-out GEMM is off by at most
    ``2^-8 (2 sum_k |x_k| |W_k| + |z|)`` a logit (the operand sum before cancellation, the output): the cell's
    ``magnitudes`` are the operand sum, the same projection run in fp64 on the parameters' magnitudes."""
    assert cell.magnitudes is not None, "the projection's rule reads the operand magnitudes from its cell"
    return (Clause(atol=U_BF16 * (2.0 * cell.magnitudes.double() + reference.double().abs())),)


#: THE CLAUSES ARE MEASURED, and these are the measurements (`pytest --oracle-margins=FILE`, read with
#: `fsla_devtools.compare.frontier_rtols`): for each relative error, the largest ABSOLUTE error any slot past it took on the
#: whole battery, from the comparisons that passed. A clause declares that relative error with twice that absolute error, so no
#: measured slot is inside a clause it fails; a re-measurement is read the same way. A rule's numbers are re-measured when the
#: cells or the hardware change, and tightening is always the safe direction. MEASURED 2026-09-15 on RTX 3080 Ti (sm_86), the
#: oracle, integration and entmax tiers: 2,700 comparisons, with the envelope of multilinear outputs held beside the clauses;
#: the envelope is gone (2026-12-02), so a slot it alone bound is held by the clauses alone until a device run re-reads the
#: frontier.
DECODE_Y = Rule("decode y", clauses=(Clause(atol=3.52e-3), Clause(atol=1.25e-3, rtol=1.0), Clause(atol=3.35e-4, rtol=1e2)))
#: The gates grade the state against the mirrored store (`fixtures.stored_step`), whose derived allowance the cell
#: carries (``upstream_atol``) and charges the int8 store's rounding, and these clauses are measured under it (Blake,
#: 2026-11-29): the oracle tier on an H100 (sm_90a), `//measure:store_oracle_tier` sample
#: 20261129T183121Z-846385-d33fb2b3 at 42bd040e
#: (data:records/fsla/measure/store_oracle_tier/20261129T183121Z-846385-d33fb2b3/output.json), 38 passing comparisons
#: over 129,049,600 slots (the planted ones excluded, every planted slot failed): the frontier 1.431e-6 past rel 0,
#: 2.384e-7 past 1e-2, 0 past 1e-1, so twice each; worst 0.436 of the allowance.
DECODE_STATE = Rule("decode state", clauses=(Clause(atol=2.862e-6), Clause(atol=4.768e-7, rtol=1e-2), Clause(rtol=1e-1)))
#: The logits' measured clauses (2026-09-14: worst 0.42 of the allowance) and the projection class's own per-slot clause.
PROJECTION_LOGITS = Rule("projection logits", clauses=(Clause(atol=1.32e-1), Clause(atol=6.42e-2, rtol=1.0), Clause(rtol=1e1)),
                         derive=_derive_projection)
ENTMAX_VALUES = Rule("entmax values", clauses=(Clause(atol=8.34e-2), Clause(atol=ENTMAX_ATOL, rtol=ENTMAX_RTOL)))
ENTMAX_GRADIENTS = Rule(
    "entmax gradients", clauses=(Clause(atol=5.96e-5), Clause(atol=ENTMAX_GRAD_ATOL, rtol=ENTMAX_GRAD_RTOL))
)
STORED_LEVELS = Rule("stored bf16 levels", clauses=(Clause(atol=1.52e-1), Clause(atol=BF16_RTOL, rtol=BF16_RTOL)))
#: THE SOLVE'S OWN bf16 STORED FORM against the reference's value rounded to bf16 (the CUDA solve writes bf16 and
#: nothing else): one bf16 unit in the last place, `2^-7` of the value (a round to nearest moves a value by at most
#: `2^-8` of itself, and the reference's own rounding may land on the neighbouring side of the cut), over the absolute
#: floor the fp32 form was held to (`ENTMAX_ATOL`). Derived, not measured.
ENTMAX_STORED_VALUES = Rule("entmax stored values", clauses=(Clause(atol=ENTMAX_ATOL, rtol=2.0 ** -7),))
#: THE ENTMAX AND SOFTMAX BACKWARDS' GRADIENTS INTO THE LOGITS, against the reference's gradient evaluated in fp64 at
#: the SAME stored bf16 values the backward reads (`tests/oracle/stored_vjp.py`), so both sides evaluate one nonlinear
#: function at one point. What is left is the kernel's fp32 arithmetic and the rounding of its bf16 result (`U_BF16` of
#: the slot): the family budget `BF16_RTOL` on the result over the absolute floor this rule already carries
#: (`ENTMAX_GRAD_ATOL`, the fp32 form's). Derived, not measured; the device run's margins (`--oracle-margins`) are to be
#: recorded. The error against the oracle's gradient at the unrounded values is reported.
ENTMAX_GRADIENTS_FROM_STORED = Rule(
    "entmax gradients from stored values", clauses=(Clause(atol=ENTMAX_GRAD_ATOL, rtol=BF16_RTOL),)
)
STORED_ROUTE = Rule(
    "stored route", clauses=(Clause(atol=2 * STORED_ROUTE_ATOL), Clause(atol=STORED_ROUTE_ATOL, rtol=STORED_ROUTE_RTOL))
)

#: THE FUSED PRODUCER'S PLANES (its pair, csrc/fsla/src/produce/tests/oracle_pair.py), each against the fp64 composition on the
#: launch's own bf16 inputs, SEEDED from the clauses that test held before it graded per slot (2026-12-02): STATED, not yet
#: measured; the device run's margins (`--oracle-margins`, read with `fsla_devtools.compare.frontier_rtols`) are owed and
#: tighten them. A stored fp32 scale within 1e-3 of the exact solve's row max (relative to the slot; the 1e-30 floor is the
#: assert's own).
PRODUCE_SCALE_RTOL = 1e-3
PRODUCE_SCALE = Rule("produce scale", clauses=(Clause(atol=1e-30, rtol=PRODUCE_SCALE_RTOL),))
#: A u8 digit within one of ``rint(255 level / max)`` (a digit is an integer, so one digit is an absolute clause).
PRODUCE_DIGIT_ATOL = 1.0
PRODUCE_DIGIT = Rule("produce digit", clauses=(Clause(atol=PRODUCE_DIGIT_ATOL),))
#: The value plane within a bf16 step of the composition's: ``2^-7`` of the slot, over the plane's own ``2^-7`` of its largest.
PRODUCE_VALUES = Rule("produce values", clauses=(),
                      derive=lambda reference, cell: (Clause(atol=2.0 ** -7 * float(reference.abs().max()), rtol=2.0 ** -7),))
#: With the lo plane, each level rebuilt from its hi digit and lo byte within 1e-3 of ITS ROW's largest (the reference's
#: last axis), an exact zero rebuilt to exactly zero (a slot whose level is zero has no allowance).
PRODUCE_LO_LEVELS = Rule(
    "produce lo-plane levels",
    clauses=(),
    derive=lambda reference, cell: (
        Clause(atol=torch.where(reference == 0, 0.0, 1e-3 * reference.abs().amax(-1, keepdim=True))),
    ),
)
#: THE QUANTIZATION ITSELF: each level-side's u8 rows as every kernel and the oracle read them (``digit / 255 x scale`` in
#: fp32, `fsla.routing.quant.ScaledBlock.dequantized`) against the fp64 floating level the producer quantizes, DERIVED from
#: the two clauses above, not measured. The composition's digit is ``rint`` of the fp32 ``255 level / max``, four fp32
#: roundings from the exact ratio (``1020 2^-24`` of a digit); the launch's digit is within `PRODUCE_DIGIT_ATOL` of it and its
#: scale within `PRODUCE_SCALE_RTOL` of the fp32 max (itself within ``2^-24`` of the max), and the dequantization rounds
#: twice. So a level is off by at most ``(PRODUCE_DIGIT_ATOL + 1/2) (1 + PRODUCE_SCALE_RTOL) / 255 + PRODUCE_SCALE_RTOL``
#: and the roundings' ``7 2^-24`` (held at ``2^-21``) of ITS ROW's largest (the reference's last axis), ``0.006889`` of it: a
#: level below ``1 / 510`` of its row's largest rounds to digit 0 and reads as an exact zero inside that bound. An exact
#: zero reads exactly zero (the rows' law, docs/specs/interface/operands.md), so a slot whose level is zero has no
#: allowance. The floating levels to the rows are held here; the rows to every output by each kernel's rule on the
#: dequantized operands.
PRODUCE_LEVELS_SHARE = (PRODUCE_DIGIT_ATOL + 0.5) * (1.0 + PRODUCE_SCALE_RTOL) / 255.0 + PRODUCE_SCALE_RTOL + 2.0 ** -21
PRODUCE_LEVELS = Rule(
    "produce levels",
    clauses=(),
    derive=lambda reference, cell: (
        Clause(atol=torch.where(reference == 0, 0.0, PRODUCE_LEVELS_SHARE * reference.abs().amax(-1, keepdim=True))),
    ),
)
#: The gain plane, the exact softplus of the gain's logit, within 1e-3 over a 1e-6 floor.
PRODUCE_GAIN = Rule("produce gain", clauses=(Clause(atol=1e-6, rtol=1e-3),))

#: THE INTRA'S PLANES (its oracle pair, csrc/fsla/src/intra/tests/oracle_pair.py), each against the fp64 within-window term on
#: the bundle's own dequantized operands, DERIVED, not measured: a pair's weight is its levels' exact integer products
#: multiplied in fp32 with the writer's factor (at most seven fp32 roundings at four levels, under 2^-21 of it), rounded once
#: to bf16 (`U_BF16` of it), times a raw bf16 value exactly, summed in fp32 over at most a window's 1,024 writers (under 2^-14
#: of the sum of the terms' sizes); every term is a nonnegative weight times a value, so a slot is off by at most `(2^-8 +
#: 2^-14 + 2^-21)` of its operand magnitude `sum_s P(t, s) |v(s)|` (the cell's ``magnitudes``, the same term on the values'
#: magnitudes; the den's are its own sums), held at `2^-7` of it. The device run's margins (`--oracle-margins`, read with
#: `fsla_devtools.compare.frontier_rtols`) are owed and tighten it.
INTRA_MAGNITUDE = 2.0 ** -7


def _derive_intra(reference, cell):
    """The intra's derived class: `INTRA_MAGNITUDE` of each slot's operand magnitude, the cell's ``magnitudes``."""
    assert cell.magnitudes is not None, "the intra's rule reads the operand magnitudes from its cell"
    return (Clause(atol=INTRA_MAGNITUDE * cell.magnitudes.double()),)


INTRA_NUM = Rule("intra num", clauses=(), derive=_derive_intra)
INTRA_DEN = Rule("intra den", clauses=(), derive=_derive_intra)

#: THE COMPOSED PREFILL'S READOUT AND STATE (the op's oracle pair, hardware/kernels/prefill/tests/oracle_pair.py), each against
#: the fp64 recurrence on the bundle's own dequantized operands, DERIVED, not measured, and RULED (Blake, 2026-12-02: these
#: values). Every pair's weight is a nonnegative product of its levels, so each sum is off by at most a share of its OPERAND
#: MAGNITUDE, the same sum on the values' magnitudes. The carry's path rounds three times to bf16 (the write coefficient's
#: expansion, the published image of the state, the read coefficient's expansion: `U_BF16` of a term or of a leaf's `|S|`,
#: which is at most its terms' magnitude) and sums in fp32, its terms docs/specs/kernels/carry.md#oracle-rule's: the fold,
#: `(T / 16) 2^-23`, and the readout over a box with its tile adds, `(N / 16) 3 2^-24`, together `2^-9 + 3 2^-12` (`11 2^-12`)
#: of the magnitude at `T = 2^18` tokens and `N = 2^16` leaves (`5 2^-12` at `T = N = 2^16`); the intra's share is under
#: `INTRA_MAGNITUDE`, and the plane takes the two terms' sum in fp32. So `num` and `den` are each off by at most
#: `PREFILL_MAGNITUDE` of their magnitudes (`3 2^-8 + 60 2^-24 + 11 2^-12` and the second order, `0.014454 < 2^-6`).
#: THE READOUT divides them, ONE QUOTIENT A SLOT OVER THE `G` READERS IT JOINS: `y = (sum_g r_g num_g) / (sum_g r_g den_g +
#: eps)`, `r_g` reader `g`'s factor (`fsla.ops.readout.reader_factor`, the product the comparison's planes are taken in), eps
#: applied once; `G = 1` is one reader's ratio (`READOUT_READERS`). `M` and `den` are the slot's magnitudes summed over its
#: readers (the cell's ``magnitudes`` hold `A = (M + |y| den) / (den + eps)`). Each `r_g num_g` and `r_g den_g` is one fp32
#: product and their sums over `G` at most `G - 1` fp32 adds a term, so with `gamma = G 2^-24 / (1 - G 2^-24)` the joint
#: numerator is off by at most `gamma` of `sum_g |r_g num_g| <= (1 + delta) M` (its terms' signs may cancel, so it is charged
#: on the magnitude) and the joint mass by `gamma` of itself (its terms are nonnegative): both inside `delta_G = delta + gamma
#: (1 + delta)` of their magnitudes, `delta = PREFILL_MAGNITUDE` each reader's planes' share. Their quotient is off the
#: oracle's `y` by at most `delta_G / (1 - delta_G)` of `A`, and the readout's last operations move that quotient `q` by at
#: most `PREFILL_READOUT_ROUNDING` of `|q|`: eps in fp32 and `+ eps` (each under `2^-24` of the joint mass plus eps), the
#: division (a reciprocal refined by one Newton step, within `2 2^-24`, and the product with the numerator), `5 2^-24` with
#: the second order under `2^-21`, then `y`'s bf16 rounding (`U_BF16`): `2^-8 + 2^-21`. As `|q| <= |y| + delta_G / (1 -
#: delta_G) A`, a slot is off by at most `(1 + PREFILL_READOUT_ROUNDING) delta_G / (1 - delta_G) A + PREFILL_READOUT_ROUNDING
#: |y|`. The last term is the slot's own `|y|`, which `A` bounds by `(den + eps) / (2 den + eps)` of itself: half of `A` on
#: a warm read (`den >> eps`), all of it on a COLD read (`den <~ eps`), so a slot is held at most `0.017888 A` warm and
#: `0.019842 A` cold at `G = 1` (`0.017892 A` and `0.019846 A` at `G = 64`). The per-head readout's form (`w = r / (den r +
#: eps)`, `y = num w`, `fsla.ops.readout.model`) is the `G = 1` case, operation for operation. A numerator error a call's entry
#: declares (the cell's ``upstream_atol``, `U / (den + eps)`) passes through the same quotient and rounding, `(1 +
#: PREFILL_READOUT_ROUNDING) / (1 - delta_G)` of it. Every sum and quotient is in fp32's normal
#: range. The state the call hands back is the fold's sums alone, one bf16 rounding (the expansion) and the fold's fp32 sums:
#: `PREFILL_STATE_MAGNITUDE` (`2^-8 + 24 2^-24 + 2^-9`, `0.005861 < 2^-7`) of its magnitude, the cell's ``upstream_atol``
#: charging the store's rounding (twice the s24 quantum, `tests.oracle.cells.state_quantum`, as the decode state's); the
#: chained call's readout adds the entry state's store rounding read through each reader's leaf weights
#: (`tests.oracle.cells.entry_rounding`). The device run's margins (`--oracle-margins`, read with
#: `fsla_devtools.compare.frontier_rtols`) record the worst error a rule allows; they are owed.
PREFILL_MAGNITUDE = 2.0 ** -6
PREFILL_STATE_MAGNITUDE = 2.0 ** -7
#: The readout's own share of its quotient: its last fp32 operations' `2^-21` and `y`'s bf16 rounding.
PREFILL_READOUT_ROUNDING = U_BF16 + 2.0 ** -21
#: The readers a slot of `y` joins: one, `y` is a read head's (docs/specs/interface/op.md#bf16-output).
READOUT_READERS = 1


def readout_share(readers: int) -> float:
    """`delta_G`: the joint numerator's and mass's share of their magnitudes over ``readers`` readers, each reader's
    planes' `PREFILL_MAGNITUDE` and the readers' products and fp32 sum."""
    gamma = readers * 2.0 ** -24 / (1.0 - readers * 2.0 ** -24)
    return PREFILL_MAGNITUDE + gamma * (1.0 + PREFILL_MAGNITUDE)


def _derive_prefill_readout(reference, cell):
    """The readout's derived class: `(1 + PREFILL_READOUT_ROUNDING) delta_G / (1 - delta_G)` of each slot's `(M + |y| den) /
    (den + eps)` (the cell's ``magnitudes``, `delta_G` `readout_share(READOUT_READERS)`) and `PREFILL_READOUT_ROUNDING` of the
    oracle's `|y|`, with the cell's ``upstream_atol`` (added once by the rule's form) carried through the quotient and the
    rounding."""
    assert cell.magnitudes is not None, "the prefill readout's rule reads the readout's magnitudes from its cell"
    share = readout_share(READOUT_READERS)
    quotient = (1.0 + PREFILL_READOUT_ROUNDING) / (1.0 - share)
    y = reference.double().abs()
    upstream = torch.as_tensor(cell.upstream_atol, dtype=torch.float64, device=y.device)
    return (Clause(atol=quotient * share * cell.magnitudes.double().to(y.device)
                   + PREFILL_READOUT_ROUNDING * y + (quotient - 1.0) * upstream),)


def _derive_prefill_state(reference, cell):
    """The handed-back state's derived class: `PREFILL_STATE_MAGNITUDE` of each slot's magnitude, the cell's ``magnitudes``."""
    assert cell.magnitudes is not None, "the prefill state's rule reads the state's magnitudes from its cell"
    return (Clause(atol=PREFILL_STATE_MAGNITUDE * cell.magnitudes.double()),)


PREFILL_READOUT = Rule("prefill readout", clauses=(), derive=_derive_prefill_readout)
PREFILL_STATE = Rule("prefill state", clauses=(), derive=_derive_prefill_state)

#: THE CARRY'S OWN OUTPUTS (its oracle pair, csrc/fsla/src/carry/tests/oracle_pair.py), DERIVED from its arithmetic and
#: ruled (Blake, 2026-12-02; docs/specs/kernels/carry.md#oracle-rule): `num` and `den` within `CARRY_MAGNITUDE`, the exit
#: state within `CARRY_STATE_MAGNITUDE` and the store's rounding, of their operand magnitudes (`fixtures.carry_rule_cells`).
CARRY_MAGNITUDE = 2.0 ** -6
CARRY_STATE_MAGNITUDE = 2.0 ** -7


def _derive_carry(reference, cell):
    """The carry's ``num`` and ``den`` class: `CARRY_MAGNITUDE` of each slot's operand magnitude, the cell's ``magnitudes``."""
    assert cell.magnitudes is not None, "the carry's rule reads the operand magnitudes from its cell"
    return (Clause(atol=CARRY_MAGNITUDE * cell.magnitudes.double()),)


def _derive_carry_state(reference, cell):
    """The carry's exit state class: `CARRY_STATE_MAGNITUDE` of each slot's magnitude, the cell's ``magnitudes``."""
    assert cell.magnitudes is not None, "the carry state's rule reads the state's magnitudes from its cell"
    return (Clause(atol=CARRY_STATE_MAGNITUDE * cell.magnitudes.double()),)


CARRY_NUM = Rule("carry num", clauses=(), derive=_derive_carry)
CARRY_DEN = Rule("carry den", clauses=(), derive=_derive_carry)
CARRY_STATE = Rule("carry state", clauses=(), derive=_derive_carry_state)

#: THE READOUT AGAINST ITS HOST MODEL (`fsla.ops.readout.model`, the kernel's arithmetic operation for operation, each fp32
#: operation rounded once): every slot EQUAL, an allowance of zero.
READOUT_MODEL = Rule("readout model", clauses=(Clause(atol=0.0),))

#: EVERY RULE, for the test that holds each to declaring its clauses and their measurement.
RULES = (
    DECODE_Y,
    DECODE_STATE,
    PROJECTION_LOGITS,
    ENTMAX_VALUES,
    ENTMAX_GRADIENTS,
    ENTMAX_STORED_VALUES,
    ENTMAX_GRADIENTS_FROM_STORED,
    STORED_LEVELS,
    STORED_ROUTE,
    PRODUCE_SCALE,
    PRODUCE_DIGIT,
    PRODUCE_VALUES,
    PRODUCE_LO_LEVELS,
    PRODUCE_LEVELS,
    PRODUCE_GAIN,
    INTRA_NUM,
    INTRA_DEN,
    PREFILL_READOUT,
    PREFILL_STATE,
    READOUT_MODEL,
    CARRY_NUM,
    CARRY_DEN,
    CARRY_STATE,
)
