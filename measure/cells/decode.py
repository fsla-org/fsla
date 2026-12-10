# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""FSLA'S DECODE STEP ON A DECODE CELL: the operands, the routing and the state a central decode cell states, as the step
takes them.

A central decode cell (`fsla_devtools.cells.decode`, kind `decode` of the one form) states one step's input, or a chain
of steps a token each: each level-side's live digits as a count (`dense`, `k<n>`, or `zero`), the write heads and the
read heads a write head (``G``, every head by one read tuple or by a cycle of them), the value width, the state's
declared level order where it states one, and the state the step steps from (`fresh`, the empty state; `carried`, a
drawn one). `topology` declares the cell's routing in fsla's terms -- a `dense` entry the dense activation (`softmax`,
which makes no exact zeros), a `k<n>` or `zero` entry an opaque one (which may) -- so the state's level order is the one
the cell's density gives, the order the step's work function prices (measure/floors/decode_step_work.py `order`); a
cell that declares its order declares the activations that give it. `steps` builds what each step is handed, `step` a
one-step cell's.
"""
from __future__ import annotations


def topology(cell):
    """The cell's routing as a `fsla.routing.types.Topology`, read head ``g`` by the cell's read tuple ``g mod n`` (one
    tuple every head reads by, or a cycle of them). A cell that states no order declares each entry by its density: a
    `dense` entry `softmax`, a `k<n>` or `zero` entry opaque. A cell that DECLARES its level order (``order``, the levels
    outermost first) declares the activations that give it: the state orders its levels by how many parties -- the write
    side, then each read head -- read them dense, the fewest outermost and ties in the declared order
    (`fsla._state.level_order`), so each level is declared dense by as many parties as its place needs."""
    from fsla_devtools.cells.form import entry

    from fsla.routing.types import OpaqueActivation, Topology, softmax

    r = cell.routing
    heads = [r.read[g % len(r.read)] for g in range(cell.group)]
    if not cell.order:
        def activation(word):
            return softmax() if entry(word)[0] == "dense" else OpaqueActivation()

        return Topology(widths=r.topology, write=tuple(map(activation, r.write)),
                        read=tuple(tuple(map(activation, head)) for head in heads))
    dense = dict.fromkeys(range(r.D), 0)
    for before, level in zip(cell.order, cell.order[1:]):
        dense[level] = dense[before] + (1 if level < before else 0)
    if max(dense.values()) > 1 + cell.group:
        raise ValueError(f"{cell.name}: no declaration of {1 + cell.group} parties gives the level order {cell.order}")

    def side(party):
        return tuple(softmax() if dense[level] > party else OpaqueActivation() for level in range(r.D))

    return Topology(widths=r.topology, write=side(0), read=tuple(side(1 + g) for g in range(cell.group)))


def seed(state, entry) -> None:
    """Write a carried cell's entry state -- ``[B H, N, dv + 1]`` fp32 in canonical leaf order (the declared levels, level 0
    the most significant digit) -- into ``state``'s plane, in its stored order and format
    (`fsla.ops.state_format.encode_pages`): the inverse of `DenseState.materialize`."""
    import torch

    from fsla.ops.state_format import encode_pages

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
    from fsla.routing.factors import RouteFactors

    routing = topology(cell)
    if tuple(routing.padded_widths) != tuple(cell.routing.topology):
        raise ValueError(f"{cell.name}: the state pads the widths {cell.routing.topology} to {routing.padded_widths}; a "
                         "decode cell's leaves are the state's")
    drawn = realize(cell, device=device)
    tokens = [slice(t, t + 1) for t in range(cell.tokens)]
    steps_ = [(RouteFactors.from_levels(routing, tuple(x[:, t] for x in drawn.read), tuple(x[:, t] for x in drawn.write)),
               drawn.v[:, t]) for t in tokens]
    state = fsla.dense_state(routing, batch=cell.B, write_heads=cell.H, d_v=cell.dv, device=device)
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
