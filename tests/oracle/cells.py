# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE ORACLE'S CELLS: the routing draws, the declared store's rounding and the readout's and carry's tolerance cells.

``k_tok`` (a token's nonzero digits per level, the routing sparsity) is a property
of the DRAW here and of nothing in the kernel -- which is the design's whole claim,
so the fixtures state it explicitly and the kernel is never told.
"""
from __future__ import annotations

import torch
from fsla_devtools.compare import Cell

from fsla.ops import carry as carry_ops
from fsla.ops.state_format import _EXP_MIN, _MANTISSA_MAX
from tests.oracle import reference


def simplex(shape, k_tok, gen, device, live=None):
    """A row-normalized draw with exactly ``k_tok`` nonzeros per row, or dense.

    ``live`` truncates the row to its FIRST ``live`` digits -- STRUCTURED support, as
    against ``k_tok``'s unstructured one. The two are different questions: unstructured
    sparsity at long ``T`` still reaches every atom, so only a truncation can produce an
    atom the routing never touches (the idle-resident cell). It is applied after both
    draws so a cell's RNG stream does not depend on it.
    """
    x = torch.rand(shape, device=device, dtype=torch.float64, generator=gen)
    if k_tok is not None and k_tok < shape[-1]:
        keep = torch.zeros(shape, device=device, dtype=torch.float64)
        idx = torch.argsort(torch.rand(shape, device=device, generator=gen), dim=-1)[..., :k_tok]
        keep.scatter_(-1, idx, 1.0)
        x = x * keep
    if live is not None and live < shape[-1]:
        x[..., live:] = 0.0
    return x / x.sum(-1, keepdim=True)


def with_gain(write, g_write):
    """A fixture's write levels with its drawn gain folded into level 0, as a producer folds its own
    (docs/specs/interface/operands.md): ``W = g prod_l k_l`` either way, and each level's share is unchanged."""
    write = tuple(write)
    return (write[0] * g_write[..., None].to(write[0].dtype), *write[1:])


def assert_fresh_binary():
    """DEVICE-SIDE, because a path or hash check cannot catch an extension trap: the carry family's build stamp is
    a fact only a built kernel produces (`fsla.ops.carry.build_stamp`)."""
    return carry_ops.build_stamp()


#: One fp32 rounding's largest relative error, the unit the deposit's ``w v`` is charged in (`deposit_rounding`).
U_FP32 = 2.0 ** -24


def deposit_rounding(levels):
    """The fp32 deposit's ``w v`` against the oracle's, relative to ``|w v|``: a level's amplitude is two products on
    the device and one on the host (3 units a level), ``w`` is ``D - 1`` products and ``w v`` one: ``4 D`` units."""
    return 4 * levels * U_FP32


def state_quantum(state):
    """Each slot's storage quantum in the int8 state format, ``2^e`` with ``e = max(k - 23, -126)`` from its (leaf,
    32-channel group)'s largest magnitude ``f * 2^k``, the channels past ``d_v`` zero; zero on the mass column and on an
    all-zero group (`fsla.ops.state_format.encode_pages`)."""
    d_v = state.shape[-1] - 1
    DV = -(-d_v // 32) * 32
    values = torch.nn.functional.pad(state[..., :d_v].double(), (0, DV - d_v))
    groups = values.reshape(*state.shape[:-1], DV // 32, 32)
    amax = groups.abs().amax(-1, keepdim=True)
    _, k = torch.frexp(amax)
    quantum = torch.ldexp(torch.ones_like(groups), (k - 23).clamp_min(_EXP_MIN).expand_as(groups))
    quantum = torch.where(amax == 0, torch.zeros_like(quantum), quantum).reshape(*state.shape[:-1], DV)[..., :d_v]
    return torch.cat([quantum, torch.zeros_like(state[..., d_v:]).double()], -1)


def state_rounded(state):
    """THE DECLARED STORE in fp64 (docs/guides/testing.md#tolerance-discipline, rule 3): every leaf-channel rounded once to its
    group's s24 quantum (`state_quantum`) and held inside the mantissa's bound, the mass untouched. It is the identity
    on a stored state, so it rounds exactly the leaves a step wrote."""
    quantum = state_quantum(state)
    d_v = state.shape[-1] - 1
    out = state.double().clone()
    q = quantum[..., :d_v]
    m = torch.round(out[..., :d_v] / q.clamp_min(2.0 ** -149)).clamp(-_MANTISSA_MAX, _MANTISSA_MAX)
    out[..., :d_v] = torch.where(q == 0, out[..., :d_v], m * q)
    return out


def stored_step(state, before, levels, allowance=None):
    """One decode step's oracle ``state`` (the fp64 recurrence's, from ``before``) through the declared store
    (`state_rounded`), and each slot's DERIVED allowance, carried along a chain; the allowance is the cell's
    ``upstream_atol`` (`Cell`). A step that writes a leaf moves the kernel's stored value from the mirror's by at
    most ``2 q + deposit_rounding(D) |w v|``: the kernel rounds its fp32 deposit (one `fmaf`, within ``q / 4`` at the top
    of its group) at its own group's exponent (``q / 2``, and a quantum at most ``2 q`` where the fp32 group maximum
    crosses a power of two), the mirror rounds the fp64 deposit (``q / 2``), and ``w v`` is fp32. ``q`` is the mirror's
    quantum (`state_quantum`) and ``|w v|`` the step's deposit, which is ``|state - before|``: one product, no
    cancellation to charge. A leaf the step did not write (its mass unchanged) adds nothing, so the clauses alone hold
    it, and the mass (``m + w`` in fp32) likewise. ``before`` is the step's entry state; ``levels`` the routing's ``D``.
    Returns ``(rounded state, allowance)``."""
    prior = before.double()
    rounded = state_rounded(state)
    written = (state[..., -1] != prior[..., -1]).unsqueeze(-1)
    deposit = (state.double() - prior).abs()
    step = 2.0 * state_quantum(rounded) + deposit_rounding(levels) * deposit
    step = torch.where(written, step, torch.zeros_like(step))
    step[..., -1] = 0.0
    return rounded, step if allowance is None else allowance + step


def prefill_magnitudes(routes, values, entry=None):
    """``(M, den)`` in fp64 on the bundle's own dequantized operands (`tests/oracle/reference.py`): the prefill's
    numerator on the values' magnitudes ``[B, T, H, d_v]`` -- its OPERAND MAGNITUDE, every pair's nonnegative weight
    times ``|v|``, the inter term's from ``|entry|`` where a state enters -- and its denominator ``[B, T, H]``, the
    inter and the intra terms summed."""
    from fsla.ops.window import window_of

    read, write = routes.dequantized()
    read, write = tuple(x.double() for x in read), tuple(x.double() for x in write)
    widths, window, v = routes.topology.widths, window_of(), values.double().abs()
    state_in = None if entry is None else entry.double().abs()
    inter_num, inter_den, _ = reference.inter_reference(read, write, v, widths, window, state_in=state_in)
    intra_num, intra_den = reference.intra_reference(read, write, v, widths, window)
    return inter_num + intra_num, inter_den + intra_den


def prefill_readout_cell(routes, values, y_ref, entry=None, upstream=0.0):
    """THE READOUT'S CELL (`tolerances.PREFILL_READOUT`): its ``magnitudes`` ``(M + |y| den) / (den + eps)`` per slot,
    from :func:`prefill_magnitudes` and the oracle's readout ``y_ref``; ``upstream`` a numerator error the call's entry
    declares (the stored state's rounding read back), carried over the same denominator as its ``upstream_atol``."""
    from fsla.ops.constants import READOUT_EPS

    M, den = prefill_magnitudes(routes, values, entry)
    den = den.unsqueeze(-1)
    over = den + READOUT_EPS
    return Cell(magnitudes=(M + y_ref.double().abs() * den) / over, upstream_atol=upstream / over)


def carry_rule_cells(routes, values, state_ref, entry=None):
    """THE CARRY'S CELLS ``(num, den, state)`` (`tolerances.CARRY_NUM`, `CARRY_DEN`, `CARRY_STATE`): each one's
    ``magnitudes`` the inter term on the values' magnitudes ``|v|`` and ``|entry|`` -- every weight is nonnegative, so
    this is each output's OPERAND MAGNITUDE -- and the state's ``upstream_atol`` the store's rounding, twice the s24
    quantum of the oracle's state ``state_ref`` (:func:`state_quantum`)."""
    from fsla.ops.window import window_of

    read, write = routes.dequantized()
    read, write = tuple(x.double() for x in read), tuple(x.double() for x in write)
    state_in = None if entry is None else entry.double().abs()
    num, den, state = reference.inter_reference(read, write, values.double().abs(), routes.topology.widths, window_of(),
                                                state_in=state_in)
    from tests.oracle.tolerances import carry_fold_error

    image, _, _ = reference.inter_reference(read, write, values.double(), routes.topology.widths, window_of(),
                                             state_in=entry, absolute_image=True)
    return (Cell(magnitudes=image, upstream_atol=carry_fold_error(routes.tokens) * num), Cell(magnitudes=den),
            Cell(magnitudes=state, upstream_atol=2.0 * state_quantum(state_rounded(state_ref))))


def prefill_state_cell(routes, values, state_ref, entry=None):
    """THE HANDED-BACK STATE'S CELL (`tolerances.PREFILL_STATE`): the carry's exit state's (:func:`carry_rule_cells`),
    the state the call hands back."""
    return carry_rule_cells(routes, values, state_ref, entry)[2]


def entry_rounding(routes, state_ref):
    """The numerator error ``[B, T, H, d_v]`` a call reads from its entry state's store: each leaf-channel off the
    oracle's by at most twice its s24 quantum (:func:`state_quantum`), read through every reader's leaf weights (the
    inter term on a state of those quanta, no deposit)."""
    from fsla.ops.window import window_of

    read, write = routes.dequantized()
    read, write = tuple(x.double() for x in read), tuple(x.double() for x in write)
    quanta = 2.0 * state_quantum(state_rounded(state_ref))
    B, T, H_w = routes.batch, routes.tokens, routes.write_heads
    zero = torch.zeros(B, T, H_w, quanta.shape[-1] - 1, dtype=torch.float64, device=quanta.device)
    num, _den, _ = reference.inter_reference(read, write, zero, routes.topology.widths, window_of(), state_in=quanta)
    return num


def in_truth(x: torch.Tensor, routes) -> torch.Tensor:
    """A kernel's ``num`` ``[B, T, H, C]`` or ``den`` ``[B, T, H]`` in the recurrence's units, fp64: times each token's
    reader factor, which the carry's and the intra's sums leave out (`fsla.ops.prefill`)."""
    from fsla.ops.prefill import reader_factor

    B, T, H = routes.batch, routes.tokens, routes.heads
    r = reader_factor(routes).double().reshape(B, H, T).transpose(1, 2)
    return x.double() * (r if x.dim() == 3 else r.unsqueeze(-1))


def relative(actual, reference):
    scale = max(1e-30, float(reference.abs().max()))
    return float((actual.double() - reference.double()).abs().max()) / scale
