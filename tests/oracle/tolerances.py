"""THE NUMERIC BAND, stated ONCE for every tier that grades against the oracle.

The comparison basis is fixed by the arms, not by a file: the fp64 oracle
(`fsla.oracle.naive.naive_fsla`) is the reference, the kernel arm stores bf16, and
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
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from fsla_devtools.compare import Cell, Clause, Rule, allowances, assert_slots_close

#: The derived bf16 family budget. See the module docstring for the derivation.
BF16_RTOL = 1e-2

#: Half a normal BF16 step relative to the start of its binade.
U_BF16 = 2.0 ** -8
#: The smallest normal is 2^-126. Seven fraction bits put adjacent subnormals 2^-133 apart.
_BF16_HALF_STEP = 2.0 ** -134


def bf16_rounding(magnitude):
    """One round to nearest with gradual underflow, given a bound on the unrounded magnitude."""
    return torch.where(magnitude == 0, 0.0, (U_BF16 * magnitude).clamp_min(_BF16_HALF_STEP))


#: THE PRODUCTION ENTMAX SOLVE'S RATIFIED TOLERANCES against the fp64 reference solve (values and their gradients),
#: and the stored bf16 levels' (`tests/integration/test_production_levels.py` states their derivation beside the seam).
#: Never loosened.
ENTMAX_RTOL, ENTMAX_ATOL = 2e-5, 2e-6
ENTMAX_GRAD_RTOL, ENTMAX_GRAD_ATOL = 5e-5, 5e-6
STORED_ROUTE_RTOL, STORED_ROUTE_ATOL = 4e-3, 2e-3


def _derive_projection(reference, cell):
    """The projection's declared class: a bf16-operand, fp32-accumulate, bf16-out GEMM is off by at most
    twice 2^-8 of the operand sum before cancellation plus one BF16 rounding of the output. The cell's
    ``magnitudes`` are the operand sum, the same projection run in fp64 on the parameters' magnitudes."""
    assert cell.magnitudes is not None, "the projection's rule reads the operand magnitudes from its cell"
    return (Clause(atol=2.0 * U_BF16 * cell.magnitudes.double() + bf16_rounding(reference.double().abs())),)


#: THE CLAUSES ARE MEASURED, and these are the measurements (`pytest --oracle-margins=FILE`, read with
#: `fsla_devtools.compare.frontier_rtols`): for each relative error, the largest ABSOLUTE error any slot past it took on the
#: whole battery, from the comparisons that passed. A clause declares that relative error with twice that absolute error, so no
#: measured slot is inside a clause it fails; a re-measurement is read the same way. A rule's numbers are re-measured when the
#: cells or the hardware change, and tightening is always the safe direction. MEASURED 2026-09-15 on RTX 3080 Ti (sm_86), the
#: oracle, integration and entmax tiers: 2,700 comparisons, with the envelope of multilinear outputs held beside the clauses;
#: the envelope is gone (2026-12-02), so a slot it alone bound is held by the clauses alone until a device run re-reads the
#: frontier.
DECODE_Y_MEASURED = (Clause(atol=3.52e-3), Clause(atol=1.25e-3, rtol=1.0), Clause(atol=3.35e-4, rtol=1e2))


def _derive_decode_y(reference, cell):
    """Add one BF16 output rounding to each measured Decode clause."""
    rounding = bf16_rounding(reference.double().abs())
    return tuple(Clause(atol=clause.atol + rounding, rtol=clause.rtol) for clause in DECODE_Y_MEASURED)


# Preserve the decode geometry and graph pair limits while checking each result
# independently against DECODE_Y. The analytic mass case keeps its relative bound.
DECODE_PAIR_RTOL = 0.016
DECODE_PAIR_ATOL = 1e-5
DECODE_POWER_OF_TWO_MASS = Rule("decode power-of-two mass", clauses=(Clause(atol=0, rtol=1e-6),))


#: Blake (2026-12-21), on charging the bf16 output's rounding, as the prefill's readout does: "ok".
DECODE_Y = Rule("decode y", clauses=(), derive=_derive_decode_y)
#: The gates grade the state against the mirrored store (`fixtures.stored_step`), whose derived allowance the cell
#: carries (``upstream_atol``) and charges the int8 store's rounding, and these clauses are measured under it (Blake,
#: 2026-11-29): the oracle tier on an H100 (sm_90a), `//measure:store_oracle_tier` sample
#: 20261129T183121Z-846385-d33fb2b3 at 42bd040e
#: (data:records/fsla/measure/store_oracle_tier/20261129T183121Z-846385-d33fb2b3/output.json), 38 passing comparisons
#: over 129,049,600 slots: the frontier 1.431e-6 past rel 0,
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
#: Host composition only. The torch gradient is rounded to BF16 and compared with the closed form at
#: the same activation values. Its BF16 rounding allowance does not apply to the fused producer's FP32
#: pullback from U8 digits, explicit support and saved gains.
ENTMAX_GRADIENTS_FROM_STORED = Rule(
    "entmax gradients from stored values", clauses=(Clause(atol=ENTMAX_GRAD_ATOL, rtol=BF16_RTOL),)
)
STORED_ROUTE = Rule(
    "stored route", clauses=(Clause(atol=2 * STORED_ROUTE_ATOL), Clause(atol=STORED_ROUTE_ATOL, rtol=STORED_ROUTE_RTOL))
)

#: THE PRODUCER FAMILIES' PLANES, each against the fp64 composition on the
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
#: THE QUANTIZATION ITSELF: each level-side's u8 rows as every kernel and the oracle read them (``digit / 255 x scale`` in
#: fp32, `fsla.operands.quant.ScaledBlock.dequantized`) against the fp64 floating level the producer quantizes, DERIVED from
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

#: An intra term has exact level Grams, at most 16 fp32 roundings for the units, scales,
#: level products and read multiplier, and one bf16 weight rounding. Against the dequantized
#: operands charge at most 16 reference roundings. For G <= 16 allow 15 additions within a
#: group and 16 groups of 4096/16 value steps, charging one ulp per step. With u=2^-24,
#: (1+2^-8) ((1+u)/(1-u))^16 (1+2u)^4096 (1+u)^15 - 1 < 2^-7.
#: The composed rule below separately bounds interleaved carry and intra contributions.
INTRA_MAGNITUDE = 2.0 ** -7


def _derive_intra(reference, cell):
    """The intra's derived class: `INTRA_MAGNITUDE` of each slot's operand magnitude, the cell's ``magnitudes``."""
    assert cell.magnitudes is not None, "the intra's rule reads the operand magnitudes from its cell"
    return (Clause(atol=INTRA_MAGNITUDE * cell.magnitudes.double()),)


INTRA_NUM = Rule("intra num", clauses=(), derive=_derive_intra)
INTRA_DEN = Rule("intra den", clauses=(), derive=_derive_intra)

#: docs/specs/kernels/carry.md#oracle-rule. Each factor and its product with the batch digit round to
#: bf16. At depth four the fold has eight fp32 roundings, the read has seven including its precomputed scales,
#: and each reference product contains four fp32 dequantizations of two operations each. Keep cross terms.
_CARRY_U = 2.0 ** -24
_CARRY_PAIR = (1 + U_BF16) ** 2 / (1 - _CARRY_U) ** 8
_CARRY_WRITE = _CARRY_PAIR * (1 + _CARRY_U) ** 8
_CARRY_READ = _CARRY_PAIR * (1 + _CARRY_U) ** 7
#: One truncation per 16 writers through 2^18 tokens. The s24 store is charged separately by the cell.
_CARRY_STATE = _CARRY_WRITE * (1 + 2 * _CARRY_U) ** (2 ** 18 // 16)
CARRY_STATE_MAGNITUDE = _CARRY_STATE - 1
#: A path crosses one published image and at most one sixteen-wide step per 16 leaves.
_CARRY_TILES = 2 ** 16 // 16
_CARRY_PARTIAL = _CARRY_STATE * (1 + U_BF16) * _CARRY_READ * (1 + 2 * _CARRY_U) ** _CARRY_TILES
PREFILL_STATE_MAGNITUDE = CARRY_STATE_MAGNITUDE
_PREFILL_FP32_ROUNDING = 2.0 ** -21
PREFILL_READOUT_ROUNDING = U_BF16 + _PREFILL_FP32_ROUNDING


def carry_share(read_terms: int) -> float:
    """One scale multiply, then at most G*N/16 contributions. The first add into zero is exact."""
    return _CARRY_PARTIAL * (1 + _CARRY_U) ** (read_terms * _CARRY_TILES) - 1


def readout_share(read_terms: int) -> float:
    """At most one additional intra contribution per term can interleave with the carry reductions."""
    additions = read_terms * (_CARRY_TILES + 1) - 1
    partial = max(1 + INTRA_MAGNITUDE, _CARRY_PARTIAL * (1 + _CARRY_U))
    return partial * (1 + _CARRY_U) ** additions - 1


def _derive_prefill_readout(reference, cell):
    """Propagate plane and incoming errors through the quotient before charging the final BF16 rounding."""
    assert cell.magnitudes is not None, "the prefill readout's rule reads the readout's magnitudes from its cell"
    share = readout_share(cell.read_terms)
    y = reference.double().abs()
    upstream = torch.as_tensor(cell.upstream_atol, dtype=torch.float64, device=y.device)
    magnitude = cell.magnitudes.double().to(y.device)
    # Rule adds upstream once. Only its amplification belongs in this clause.
    amplified = share * (magnitude + upstream) / (1.0 - share)
    upper = y + amplified + upstream
    return (Clause(atol=amplified + _PREFILL_FP32_ROUNDING * upper + bf16_rounding(upper)),)


def _derive_prefill_state(reference, cell):
    """The handed-back state's derived class: `PREFILL_STATE_MAGNITUDE` of each slot's magnitude, the cell's ``magnitudes``."""
    assert cell.magnitudes is not None, "the prefill state's rule reads the state's magnitudes from its cell"
    return (Clause(atol=PREFILL_STATE_MAGNITUDE * cell.magnitudes.double()),)


PREFILL_READOUT = Rule("prefill readout", clauses=(), derive=_derive_prefill_readout)
PREFILL_STATE = Rule("prefill state", clauses=(), derive=_derive_prefill_state)


def _derive_carry(reference, cell):
    """The carry's ``num`` and ``den`` class: `carry_share(cell.read_terms)` of each slot's operand magnitude, the cell's
    ``magnitudes``."""
    assert cell.magnitudes is not None, "the carry's rule reads the operand magnitudes from its cell"
    return (Clause(atol=carry_share(cell.read_terms) * cell.magnitudes.double()),)


def _derive_carry_state(reference, cell):
    """The carry's exit state class: `CARRY_STATE_MAGNITUDE` of each slot's magnitude, the cell's ``magnitudes``."""
    assert cell.magnitudes is not None, "the carry state's rule reads the state's magnitudes from its cell"
    return (Clause(atol=CARRY_STATE_MAGNITUDE * cell.magnitudes.double()),)


CARRY_NUM = Rule("carry num", clauses=(), derive=_derive_carry)
CARRY_DEN = Rule("carry den", clauses=(), derive=_derive_carry)
CARRY_STATE = Rule("carry state", clauses=(), derive=_derive_carry_state)

#: THE READOUT AGAINST ITS HOST MODEL (`tests.oracle.readout.model`, each fp32 operation
#: rounded once): every slot EQUAL, an allowance of zero.
READOUT_MODEL = Rule("readout model", clauses=(Clause(atol=0.0),))


#: A rounded FP32 reciprocal costs at most four unit roundoffs even at the largest finite mass.
#: Include the FP32 epsilon and addition. The mass seed uses the reciprocal twice, multiplies,
#: a four-channel partial and at most five shuffle additions (docs/specs/kernels/prefill-backward.md).
def _seed_allowance(reference, cell):
    assert cell.magnitudes is not None
    unit = 2.0 ** -24
    steps = 9 if reference.ndim == 4 else 24
    return (Clause(atol=(steps * unit / (1.0 - steps * unit)) * cell.magnitudes),)


READOUT_RECIPROCAL = Rule("readout reciprocal", clauses=(Clause(rtol=6 / (2**24 - 6)),))
READOUT_SEEDS = Rule("readout seeds", clauses=(), derive=_seed_allowance)


@dataclass(frozen=True, kw_only=True)
class IntraGradientCell(Cell):
    """Operand magnitudes and the reduction lengths for one routing or value plane."""

    dot: torch.Tensor | None
    channels: int
    depth: int
    terms: int
    tokens: int
    write: bool


def _derive_intra_gradient(reference, cell):
    """Bound signed contractions against operand magnitudes in the normal range.

    High digits divided by 64 have exact Grams (256 * 255² < 2²⁴). Each of
    two scale products costs at most 3D-1 roundings for 64/255, application and
    combination. Allow D products of Grams and coefficients, the derivative FMA
    or reciprocal multiply, final scaling and addition into a zero plane. The
    value sum adds G-1 terms before the one BF16 pack. As in the forward rule,
    charge a full FP32 ulp per 16-element dot step, two steps per opposite panel, including
    all G terms for dWrite. The dy dot rounds before the FMA, so its absolute
    products propagate separately even where the signed derivative cancels.
    """
    assert cell.magnitudes is not None
    u = 2.0 ** -24
    steps = 2 * ((cell.tokens + 31) // 32) * (cell.terms if cell.write else 1)
    scalar = 2 * (3 * cell.depth - 1) + cell.depth + 3
    if cell.dot is None:
        scalar += cell.terms - 1
    gain = (1 + U_BF16) * (1 + u) ** scalar * (1 + 2 * u) ** steps
    bound = (gain - 1) * cell.magnitudes
    if cell.dot is not None:
        dot_error = (1 + 2 * u) ** ((cell.channels + 15) // 16) - 1
        bound = bound + gain * dot_error * cell.dot
    return (Clause(atol=bound),)


INTRA_GRADIENT = Rule("intra gradient", clauses=(), derive=_derive_intra_gradient)


@dataclass(frozen=True, kw_only=True)
class ScanCell(Cell):
    """The signed magnitude and longest rounding path to one scan output."""

    depth: int
    tokens: int
    share: int
    pushes: int


def _scan_error(cell: ScanCell, *, gradient: bool):
    """Count roundings along a single path before summing absolute contributions."""
    u = _CARRY_U
    fp32 = 1 + u
    mma = 1 + 2 * u
    bf16 = 1 + U_BF16
    # One unit, D scales, D-1 outside digits, two BF16 conversions and the mass merge.
    factor = bf16 ** 2 * fp32 ** (2 * cell.depth + 1) * mma ** (cell.tokens // 16)
    if gradient:
        factor *= bf16 ** 2 * mma ** (cell.share // 16)
        factor *= fp32 ** (2 + 4 * (cell.depth - 1) + 30 + cell.pushes)
    # FP64 reference and magnitude each sum at most one term per token, channel and leaf.
    steps = 2 * (cell.tokens + cell.pushes) + 4 * cell.share + 100
    reference = (steps * 2.0 ** -53) / (1 - steps * 2.0 ** -53)
    return ((factor - 1 + reference) / (1 - reference)) * cell.magnitudes.double()


def _derive_scan_read(reference, cell):
    return (Clause(atol=_scan_error(cell, gradient=True)),)


def _derive_scan_state(reference, cell):
    from tests.oracle.cells import state_quantum

    error = _scan_error(cell, gradient=False)
    quantum = state_quantum(reference.double().abs() + error)
    return (Clause(atol=error + torch.where(cell.magnitudes == 0, 0.0, quantum)),)


CARRY_BACKWARD_READ = Rule("carry read gradient", clauses=(), derive=_derive_scan_read)
CARRY_REPLAY = Rule("carry replay state", clauses=(), derive=_derive_scan_state)


@dataclass(frozen=True, kw_only=True)
class ReverseCell(ScanCell):
    """Signed descending scan, one deposit list per term and one contraction per writer."""

    terms: int
    leaves: int


def _reverse_error(cell: ReverseCell, output: str):
    u, b = _CARRY_U, U_BF16
    packets = cell.tokens * cell.terms // 16
    factor = (1 + b)**3 * (1 + u)**(2 * cell.depth + 1) * (1 + 2 * u)**packets
    if output == "write":
        factor *= (1 + b) * (1 + 2 * u)**(cell.share // 16)
        factor *= (1 + u)**(1 + 4 * (cell.depth - 1) + 30 + cell.pushes)
    elif output == "values":
        tile = min(cell.leaves, 32768 // cell.share)
        factor *= (1 + b)**2 * (1 + 2 * u)**(tile // 16)
        factor *= (1 + u)**(4 * cell.depth + cell.pushes)
    steps = 2 * (cell.terms * cell.tokens + cell.leaves) + 4 * cell.share + 128
    reference = (steps * 2.0 ** -53) / (1 - steps * 2.0 ** -53)
    return (Clause(atol=((factor - 1 + reference) / (1 - reference)) * cell.magnitudes.double()),)


CARRY_BACKWARD_WRITE = Rule("carry write gradient", (), lambda _, cell: _reverse_error(cell, "write"))
CARRY_BACKWARD_VALUES = Rule("carry value gradient", (), lambda _, cell: _reverse_error(cell, "values"))
CARRY_ADJOINT = Rule("carry signed adjoint", (), lambda _, cell: _reverse_error(cell, "state"))


@dataclass(frozen=True, kw_only=True)
class AttentionGradientCell(Cell):
    """Matching cross-window and within-window contributions to a single output."""

    scan: ReverseCell
    intra: IntraGradientCell
    side: str
    projection: int


def attention_error(reference, cell):
    """Both paths share readout seeds and one final FP32 gradient addition.

    Use the larger readout allowance (24 FP32 steps) on absolute seed products
    before cancellation, then propagate through each path's own rounding factor.
    The intra dot magnitude here also includes the absolute mass-seed terms.
    """
    u = 2.0 ** -24
    scan = cell.scan
    if cell.side == "read":
        carry = _scan_error(scan, gradient=True)
    else:
        carry = _reverse_error(scan, cell.side)[0].atol
    local = _derive_intra_gradient(reference, cell.intra)[0].atol
    absolute = cell.intra.dot if cell.intra.dot is not None else cell.intra.magnitudes
    # The local rounding factor on absolute seed errors uses the same reduction lengths.
    propagated = _derive_intra_gradient(reference, replace(cell.intra, magnitudes=absolute))[0].atol
    factor = 1 / (1 - 24 * u)
    if cell.projection:
        # The layer first contracts its output gradient with the BF16 projection.
        # Its signed result is rounded to BF16 before normalization.
        factor *= (1 + U_BF16) / (1 - 2 * u * cell.projection)
    upstream = (factor - 1) * (scan.magnitudes + carry + absolute + propagated)
    error = carry + local + upstream
    return error + u * (reference.abs() + error)


def _training_error(reference, cell):
    """The propagated error at the final FP32 accumulator, plus its destination conversion."""
    error = cell.magnitudes
    if cell.narrow:
        error = error + bf16_rounding(reference.abs() + error)
    return (Clause(atol=error),)


@dataclass(frozen=True, kw_only=True)
class TrainingCell(Cell):
    narrow: bool


ATTENTION_GRADIENT = Rule("attention gradient", (), lambda ref, cell: (Clause(atol=attention_error(ref, cell)),))
TRAINING_GRADIENT = Rule("training output and gradients", (), _training_error)


def assert_bf16_publication(actual, reference, error, *, what):
    """Check the BF16 image of the independent FP32 error interval."""
    lower = (reference - error).bfloat16().double()
    upper = (reference + error).bfloat16().double()
    center, radius = (lower + upper) * 0.5, (upper - lower) * 0.5
    assert_slots_close(actual, center, rule=TRAINING_GRADIENT,
                       cell=TrainingCell(magnitudes=radius, narrow=False), what=what)


_PAIR_DISTANCE = Rule("paired implementation distance", (), lambda ref, cell: (Clause(atol=cell.magnitudes),))


def assert_slot_distance(left, right, bound, *, what):
    assert_slots_close(left, right, rule=_PAIR_DISTANCE, cell=Cell(magnitudes=bound), what=what)


def assert_oracle_pair(left, right, reference, *, rule, what, cell=None, pair_atol=None,
                       other_reference=None, other_cell=None):
    """Anchor both results. If their inputs differ, include the oracle difference in the pair bound."""
    assert_slots_close(left, reference, rule=rule, cell=cell, what=f"{what} left")
    bound, _ = allowances(reference, rule, cell)
    if other_reference is None:
        other_reference, other_cell = reference, cell
        bound = 2 * bound
    else:
        other_bound, _ = allowances(other_reference, rule, other_cell)
        bound = bound + other_bound + (reference.double() - other_reference.double()).abs()
    assert_slots_close(right, other_reference, rule=rule, cell=other_cell, what=f"{what} right")
    assert_slot_distance(left, right, bound if pair_atol is None else bound.clamp(max=pair_atol), what=what)


def segmented_readout_distance(reference, cell):
    """Compare reassociated readouts using their publication gap and per-slot rounding."""
    y = reference.double().abs()
    publication = cell.upstream_atol
    return publication + _PREFILL_FP32_ROUNDING * (cell.magnitudes + y) * 2 + 2 * bf16_rounding(y + publication)


# These compact-versus-tiled producer limits are tighter than the sum of their
# independent bounds on the shared FP64 projection.
PRODUCE_PAIR_SCALE = 1e-4
PRODUCE_PAIR_VALUES_RTOL = 2.0 ** -6
PRODUCE_PAIR_VALUES_ATOL = 1e-3


def projected_readout_reference(readout, rule, cell, weight):
    """Propagate the readout's slot error through an FP32 GEMM and BF16 output."""
    readout_bound, _ = allowances(readout, rule, cell)
    x, error = readout.double().flatten(2), readout_bound.flatten(2)
    w = weight.double().T
    product_error = error @ w.abs()
    magnitude = (x.abs() + error) @ w.abs()
    # Charge a full FP32 ulp per term, as for the training projection.
    steps = x.shape[-1] * 2.0 ** -23
    return x @ w, TrainingCell(magnitudes=product_error + steps / (1 - steps) * magnitude, narrow=True)


#: Backward interfaces with no approved arithmetic budget require exact equality for diagnostics.
BACKWARD_DIAGNOSTIC = Rule("backward diagnostic", clauses=(Clause(atol=0.0),))

#: EVERY RULE, for the test that holds each to declaring its clauses and their measurement.
RULES = (
    DECODE_Y,
    DECODE_STATE,
    PROJECTION_LOGITS,
    ENTMAX_VALUES,
    ENTMAX_GRADIENTS,
    ENTMAX_GRADIENTS_FROM_STORED,
    STORED_LEVELS,
    STORED_ROUTE,
    PRODUCE_SCALE,
    PRODUCE_DIGIT,
    PRODUCE_VALUES,
    PRODUCE_LEVELS,
    PRODUCE_GAIN,
    INTRA_NUM,
    INTRA_DEN,
    INTRA_GRADIENT,
    ATTENTION_GRADIENT,
    TRAINING_GRADIENT,
    PREFILL_READOUT,
    PREFILL_STATE,
    READOUT_MODEL,
    READOUT_SEEDS,
    READOUT_RECIPROCAL,
    BACKWARD_DIAGNOSTIC,
    CARRY_BACKWARD_READ,
    CARRY_REPLAY,
    CARRY_BACKWARD_WRITE,
    CARRY_BACKWARD_VALUES,
    CARRY_ADJOINT,
    CARRY_NUM,
    CARRY_DEN,
    CARRY_STATE,
)
