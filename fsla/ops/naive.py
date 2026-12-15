"""Canonical fp64 reference implementation for the routing-native FSLA oracle.

**THE CORRECTNESS REFERENCE IS THE TEXTBOOK, BECAUSE THE REDUCTION THEOREM SAYS
IT MUST BE.** FSLA's consumer is a gated linear-attention recurrence over a
factored sparse leaf address space, and once the routing allocations are materialized it
IS textbook gated LA: one state per leaf, a diagonal gate, a rank-one deposit,
a linear readout. So the recurrence below is written as that and nothing else --
the plain-torch few-line form a reader can check against any linear-attention
paper -- and the parts that are OURS are pushed to the edges where they can be
audited: the leaf address map (``_leaf_product``), the gate values
(``keep = (1 - rate) ** c``) and the ratio readout.

Normalization uses the ONES-COLUMN trick rather than a second recurrence. The
mass state is what you get by running the same recurrence on a value vector of
all ones, so it is not a separate object: ``v`` gains a column of ones, the
state carries ``d_v + 1`` columns, and the last one IS the mass. One recurrence,
one state, one readout -- and the state's layout is then literally the
``[B,H,N,d_v+1]`` cache both backends exchange.

Implements the recurrence exactly. There is no Q/K, no feature map, and
no privileged routing level here -- every level is an ordinary mixed-radix
routing level, and the oracle consumes already-materialized per-level, per-side
routing weights (``q_l``, ``k_l``), nonnegative and of any magnitude -- a producer's
gain is folded into them (docs/specs/interface/operands.md). Computing those weights from a
projected hidden state is PRODUCER scope and
is out of scope here.

This module is the spec alone: it depends on the oracle contract's validators
and the routing types, and on no kernel or producer.
"""

from __future__ import annotations

import torch

from fsla.ops._oracle_contract import initial_cache, validate_inputs, validate_levels
from fsla.ops.constants import READOUT_EPS
from fsla.routing.types import DecayConfig, Topology


def _leaf_capacity(widths: tuple[int, ...]) -> int:
    """``N = prod_l width_l`` -- the number of leaves the address space has.

    Derived here, from the widths alone. See :func:`_radix_strides` for why the
    oracle re-derives its own address map instead of importing production's.
    """
    capacity = 1
    for width in widths:
        capacity *= width
    return capacity


def _radix_strides(widths: tuple[int, ...]) -> tuple[int, ...]:
    """MSB-first mixed-radix strides: ``stride_l = prod(width_{l+1..D-1})``.

    **THE ORACLE DERIVES ITS OWN LEAF ADDRESSES, AND THAT IS THE POINT.** This is
    three lines that `fsla.routing.types.Topology.radix_strides` also computes, and
    the duplication is deliberate: it is the difference between a reference and a
    second opinion. Every Tier 1 gate compares the kernel against this file, and the
    kernel's addressing comes from that production property; importing it here would
    make a wrong stride convention agree with itself in every gate the repository
    has. Two independent derivations disagree when one is wrong, which is the only
    reason to have a reference at all.

    The agreement is then a TESTED CLAIM rather than an unexamined shared import:
    `tests/oracle/test_oracle_independence.py` asserts these strides equal the
    production property over the whole supported width space, and is allowed to fail.

    The convention, stated so the reader can check it without leaving the file: leaf
    ``s`` decomposes MSB-first, level 0 being the most significant digit, so level
    ``l``'s digit is ``(s // stride_l) % width_l`` with ``stride_l`` the product of
    every width BELOW it (`FSLA_V3_SPEC.md` section 2). Level ``D-1`` therefore has
    stride 1 and varies fastest.
    """
    strides = []
    for index in range(len(widths)):
        stride = 1
        for width in widths[index + 1:]:
            stride *= width
        strides.append(stride)
    return tuple(strides)


def _leaf_product(
    levels: tuple[torch.Tensor, ...], radix_strides: tuple[int, ...], N: int
) -> torch.Tensor:
    """Materialize the complete per-leaf product from per-level per-digit factors.

    ``levels[l]`` has shape ``[..., width_l]``. Returns ``[..., N]`` where leaf
    ``s``'s entry is ``prod_l levels[l][..., d_l(s)]`` under the MSB-first
    mixed-radix digit decomposition ``d_l(s) = (s // radix_strides[l]) % width_l``
    This is the oracle's one leaf-materializing step;
    it is deliberately simple and auditable rather than fast.
    """
    device = levels[0].device
    state_ids = torch.arange(N, device=device, dtype=torch.long)
    leaves = None
    for level_factors, stride in zip(levels, radix_strides):
        width = level_factors.shape[-1]
        digit = (state_ids // stride) % width
        selected = level_factors.index_select(-1, digit)
        leaves = selected if leaves is None else leaves * selected
    return leaves


def naive_fsla(
    v: torch.Tensor,
    read_levels: tuple[torch.Tensor, ...],
    write_levels: tuple[torch.Tensor, ...],
    topology: Topology,
    decay: DecayConfig,
    *,
    eps: float = READOUT_EPS,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the canonical routing-native FSLA reference in fp64 -- the executable spec.

    There is no ``q``, no ``k``, and no feature map anywhere in this function.
    Inputs are per-level per-side routing weights, nonnegative and finite, one
    tensor per level: read ``[B,T,H_w G,width_l]``, write ``[B,T,H_w,width_l]``. The op is
    defined on their products alone (docs/specs/interface/operands.md): a leaf's read is
    ``R = sum_g prod_l q_{g,l}``, its deposit ``W = prod_l k_l``, and no level need sum to 1 --
    a producer's own gain or simplex is folded into the levels it hands over. Then a
    ``Topology`` and a ``DecayConfig`` (``None`` or ``LeafMassDecay``).

    Each read has G terms, flattened in the levels as w * G + g. Sum the
    fully scaled products before contracting with the state. The values,
    decay, state and normalized result each have H_w heads.

    ``write_levels`` feeds the deposit ``W`` and trains normally, AND is what the
    ``LeafMassDecay`` clock reads: each leaf's SHARE of the token's write,
    ``c[t,s] = stop_gradient(prod_l k_l[d_l(s)] / sum_d k_l[d])`` -- scale-free, so the
    clock prices survival per unit of deposited mass whatever magnitude the levels
    carry; a level that writes nothing (its row sums to 0) has share 0 and leaves the
    clock still.

    The oracle reads the rows alone. The number of terms is the ratio of the read
    and write plane counts, and the topology's `read_terms` must equal it (a mismatch is refused). Masks and
    density guide the prefill schedule and have no role in the recurrence or its gradients
    (docs/specs/interface/masks.md).

    Returns ``(y, final_state)`` with ``y: [B,T,H_w,d_v]`` and, if
    ``output_final_state``, ``final_state: [B,H_w,N,d_v+1]`` (the last column
    carries the mass state the ratio readout divides by).

    BOTH OUTPUTS ARE ``float64``, WHATEVER THE INPUTS WERE. Inputs of any dtype
    are accepted and cast up; nothing is cast back down. This is the fp64 oracle,
    and a function that returned an fp32 ``y`` beside an fp64 state would be
    making its two claims about one run in two precisions -- an accuracy gate
    would then be comparing against a reference that had itself been rounded.
    Casting the result to a caller's working dtype is the caller's business, and
    it is the caller who knows why.

    AN INPUT THE OUTPUT DOES NOT DEPEND ON GETS ``None`` FOR ITS GRADIENT, which
    is autograd's ordinary answer and this function states nothing else. A test that
    wants a zero asserts ``grad is None`` and supplies the zero itself.
    """
    write_levels = tuple(write_levels)
    B, T, H, H_w, d_v = validate_inputs(
        v, read_levels, write_levels, topology, decay
    )
    #: DERIVED HERE, not read off `topology`. The oracle's address map is its own
    #: (see `_radix_strides`); `topology` supplies the SHAPE (`widths`), which is
    #: configuration the caller chose, never the interpretation of it.
    widths = topology.widths
    N = _leaf_capacity(widths)
    strides = _radix_strides(widths)

    v64 = v.to(torch.float64)
    read64 = tuple(level.to(torch.float64) for level in read_levels)
    write64 = tuple(level.to(torch.float64) for level in write_levels)
    validate_levels("read_levels", read64)
    validate_levels("write_levels", write64)

    #: THE ONES COLUMN. The mass state is the same recurrence run on a value of
    #: all ones, so it is a COLUMN of the value, not a second state. `[B,T,H_w,d_v+1]`.
    deposit_value = torch.cat(
        (v64, torch.ones((B, T, H_w, 1), device=v.device, dtype=torch.float64)), dim=-1)

    #: The read and write weights, materialized per leaf: `[B,T,H_w,N]` and `[B,T,H_w,N]`.
    read_terms = H // H_w
    R = _leaf_product(read64, strides, N).reshape(B, T, H_w, read_terms, N).sum(dim=3)
    W = _leaf_product(write64, strides, N)

    #: The gate. `keep[t,s] = (1 - rate[s]) ** c[t,s]` -- a DIAGONAL gate, which is
    #: what makes this the gated-LA recurrence and not something new. `rate` trains
    #: through the dials; `c`, the clock, is stop-gradient by definition.
    if decay is None:
        keep = torch.ones((B, T, H_w, N), device=v.device, dtype=torch.float64)
    else:
        dials = tuple(dial.to(device=v.device, dtype=torch.float64) for dial in decay.dials)
        rate = _leaf_product(dials, strides, N)                       # [H_w,N]
        mass = tuple(level.sum(dim=-1, keepdim=True) for level in write64)
        shares = tuple(torch.where(m > 0, level / torch.where(m > 0, m, 1.0), 0.0)
                       for level, m in zip(write64, mass, strict=True))
        c = _leaf_product(shares, strides, N).detach()                # [B,T,H_w,N]
        keep = torch.pow(1.0 - rate, c)

    #: The state, in the layout it is handed back in: one row per leaf, `d_v`
    #: columns of value plus the ones column's mass.
    state = initial_cache(
        initial_state, B=B, H=H_w, N=N, d_v=d_v, device=v.device
    )

    outputs = []
    for t in range(T):
        # S[t,s,:] = keep[t,s] * S[t-1,s,:] + W[t,s] * v[t,:]
        state = keep[:, t, ..., None] * state + W[:, t, ..., None] * deposit_value[:, t, :, None, :]
        readout = torch.einsum("bwn,bwnv->bwv", R[:, t], state)
        outputs.append(readout[..., :d_v] / (readout[..., d_v:] + eps))

    y = (torch.stack(outputs, dim=1) if outputs
         else v64.new_zeros((B, 0, H_w, d_v)))
    return y, (state if output_final_state else None)


__all__ = ["naive_fsla"]
