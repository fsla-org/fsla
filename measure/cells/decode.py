# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""FSLA'S DECODE STEP ON A DECODE CELL: the operands, the routing and the state a central decode cell states, as the step
takes them.

A central decode cell (`fsla_devtools.cells.decode`, kind `decode` of the one form) states one step's input, or a chain
of steps a token each: each level-side's live digits as a count (`dense`, `k<n>`, or `zero`), the write heads and the
read terms per write head (``G``, every head by one read tuple or by a cycle of them), the value width, the state's
declared level order where it states one, and the state the step steps from (`fresh`, the empty state; `carried`, a
drawn one). An explicit storage order takes precedence over the density heuristic.
"""
from __future__ import annotations


def topology(cell):
    """Declared geometry of the cell."""
    from fsla.topology import Topology

    return Topology(cell.routing.topology)


def _order(cell):
    """Put the fewest dense parties outermost, breaking ties in declaration order."""
    if cell.order:
        return tuple(cell.order)
    from fsla_devtools.cells.form import entry

    r = cell.routing
    rows = [r.write, *(r.read[g % len(r.read)] for g in range(cell.group))]
    return tuple(sorted(range(r.D), key=lambda i: sum(entry(row[i])[0] == "dense" for row in rows)))


def seed(state, entry) -> None:
    """Write a carried cell's entry state -- ``[B H, N, dv + 1]`` fp32 in canonical leaf order (the declared levels, level 0
    the most significant digit) -- into ``state``'s plane, in its stored order and format
    (`fsla.state_format.encode_pages`): the inverse of `DenseState.materialize`."""
    import torch

    from fsla.state_format import encode_pages

    fmt = state.format
    B, H, N, cols = state.shape
    d_v = cols - 1
    declared = entry.reshape(B * H, *fmt.B, cols)
    stored = declared.permute(0, *(1 + level for level in fmt.order), fmt.D + 1).reshape(B * H, N, cols)
    logical = torch.zeros((B * H, N, fmt.cols), dtype=torch.float32, device=entry.device)
    logical[..., :d_v] = stored[..., :d_v]
    logical[..., fmt.DV] = stored[..., d_v]
    pages = encode_pages(logical.reshape(B * H, fmt.atoms_per_bh, N // fmt.atoms_per_bh, fmt.cols))
    state._plane.copy_(pages.view_as(state._plane))


def steps(cell, device: str = "cuda"):
    """``(steps, state)``: each step's bundle and bf16 values, ``(routes, values)`` a token of the cell's draw over
    `topology` (`RouteFactors.from_levels`), and a dense state over its routing -- empty, or holding a carried cell's entry
    (`seed`). A level width the state would pad is refused: the cell's leaves are the state's."""
    from fsla_devtools.cells.decode import realize

    import fsla
    from fsla.operands.factors import RouteFactors

    routing = topology(cell)
    if tuple(routing.padded_widths) != tuple(cell.routing.topology):
        raise ValueError(f"{cell.name}: the state pads the widths {cell.routing.topology} to {routing.padded_widths}; a "
                         "decode cell's leaves are the state's")
    drawn = realize(cell, device=device)
    tokens = [slice(t, t + 1) for t in range(cell.tokens)]
    steps_ = [(RouteFactors.from_levels(routing, tuple(x[:, t] for x in drawn.read),
                                       tuple(x[:, t] for x in drawn.write), decode=True),
               drawn.v[:, t].contiguous()) for t in tokens]
    state = fsla.dense_state(routing, order=_order(cell), batch=cell.B, write_heads=cell.H, d_v=cell.dv, device=device)
    if drawn.entry is not None:
        seed(state, drawn.entry)
    return steps_, state


def step(cell, device: str = "cuda"):
    """``(routes, values, state)``: a one-step cell's bundle, values and state (`steps`); a chain is refused by name."""
    if cell.tokens != 1:
        raise ValueError(f"{cell.name}: a chain of {cell.tokens} steps; `steps` builds each")
    ((routes, values),), state = steps(cell, device=device)
    return routes, values, state


__all__ = ["seed", "step", "steps", "topology"]
