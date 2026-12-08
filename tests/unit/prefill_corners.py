# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CORNER CELLS OF THE PREFILL'S DESCRIPTORS (hardware/kernels/prefill/descriptors), derived from the registry: the op's
are the active descriptors', a kernel's own are those and the owed descriptors (`descriptors/owed`) that do not wait on it.

Each active descriptor's ranged facts are read through `hardware.registry` (`descriptors`, `expand`) and a call is made at each
fact's least and most; a descriptor added to the registry brings its cells with no edit here. The cells of one descriptor:

* the BASE cell, every fact at its middle;
* each fact ALONE at each of its corners, the others at the base's: the level widths all narrowest, all widest and one mixed
  order (widest outermost, alternating), the read heads a write head at 1 and at the planning launch's most
  (`MOST_READ_HEADS`), the value width at the descriptor's least and most, the tokens at the least, at one window, one
  past a window and at a large count (`LARGE`), the storage-innermost level at the first and at the last declared level,
  the masked level-sides at the extremes (none masked, every one masked) and one mixed (the write side's even levels,
  the read side's odd ones);
* the ALL-LEAST and ALL-MOST cells, every fact at its extreme together (the state handed at the most).

That is at most 18 cells a descriptor; the full cross of the corners is thousands (3 widths x 2 heads x 2 value widths x 4
token counts x 2 orders x 3 mask forms is 288 a descriptor), so each fact is cornered alone against the others' middle. The
tokens' and the heads' ranges end far past what a call holds in memory (2^31 - 1 tokens, 2^29 - 1 batch-heads): their
most is the largest the op's contract takes with its masks resident.

Symbols: ``kinds`` a string a level, `s` a masked level-side (each digit live at 4 / w) and `d` an unmasked one; a read side's
kinds are the same on every read head.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fsla._state import stored_width  # noqa: E402
from hardware import registry  # noqa: E402

#: the card's window in tokens (docs/specs/kernels/window.md, Hopper); the planner's host tool is run at it
WINDOW = 1024
#: the planning launch's read heads a write head at most (`carry_plan`'s refusal: "1 to 8 read heads a write head")
MOST_READ_HEADS = 8
#: a large call: a segment's default token maximum (docs/specs/interface/segments.md)
LARGE = 65536
#: the widest compiled channel share (`prefill_channel_share`, docs/specs/kernels/carry-carve.md#channel-share)
WIDEST_SHARE = 64


class Cell(NamedTuple):
    """One call of the planning launch: ``name`` its id, ``widths`` each level's digits (declared order), ``write`` and
    ``read`` the level-sides' kinds, ``read_heads`` the read heads a write head, ``tokens``, ``d_v`` the call's value width,
    ``order`` the declared levels in storage order (outermost first), ``stateful`` whether a state is handed."""
    name: str
    widths: tuple[int, ...]
    write: str
    read: str
    read_heads: int
    tokens: int
    d_v: int
    order: tuple[int, ...]
    stateful: int

    @property
    def inner(self) -> int:
        return self.order[-1]

    @property
    def share(self) -> int:
        """The arm's channel share the host's matcher maps ``d_v`` to: its 32-channel group, at most 64."""
        return min(stored_width(self.d_v), WIDEST_SHARE)

    @property
    def masks(self) -> tuple[str, tuple[str, ...]]:
        return self.write, (self.read,) * self.read_heads


def _order(levels: int, inner: int) -> tuple[int, ...]:
    return (*(l for l in range(levels) if l != inner), inner)


def _kinds(levels: int, form: str) -> tuple[str, str]:
    """The (write, read) kinds of a mask form: no level-side masked, every one, or the write side's even levels and the read
    side's odd ones."""
    if form == "none":
        return "d" * levels, "d" * levels
    if form == "all":
        return "s" * levels, "s" * levels
    even = "".join("s" if l % 2 == 0 else "d" for l in range(levels))
    return even, even.translate(str.maketrans("sd", "ds"))


def _descriptor_ranges(contexts) -> dict:
    """A descriptor's facts as its contexts state them: each int fact's (least, most) over them, the value widths as points."""
    ints = [n for n, v in contexts[0].facts.items() if isinstance(v, tuple) and all(isinstance(x, int) for x in v)]
    ranges = {name: (min(c.facts[name][0] for c in contexts), max(c.facts[name][1] for c in contexts)) for name in ints}
    ranges["d_v_points"] = sorted({c.facts["d_v"][0] for c in contexts})
    return ranges


def _cells_of(name: str, r: dict) -> list[Cell]:
    levels = r["levels"][0]
    bits = [r[f"width_bits_{k + 1}"] for k in range(levels)]
    narrow, widest = (tuple(1 << b[0] for b in bits), tuple(1 << b[1] for b in bits))
    mixed = tuple(widest[k] if k % 2 == 0 else narrow[k] for k in range(levels))
    middle = tuple(1 << ((b[0] + b[1]) // 2) for b in bits)
    points = r["d_v_points"]
    last = r[f"stored_level_{levels}"]
    inner_least, inner_most = last[0] - 1, last[1] - 1
    heads_most = min(r["batch_heads"][1], MOST_READ_HEADS)
    tokens_lo, tokens_hi = r["tokens"]
    token_corners = [t for t in (tokens_lo, WINDOW, WINDOW + 1, LARGE) if tokens_lo <= t <= tokens_hi]

    def cell(label, widths=middle, form="mixed", heads=(r["batch_heads"][0] + heads_most) // 2, tokens=4 * WINDOW,
             d_v=points[len(points) // 2], inner=(inner_least + inner_most) // 2, stateful=r["stateful"][0]):
        write, read = _kinds(levels, form)
        return Cell(f"{name} {label}", tuple(widths), write, read, heads, tokens, d_v, _order(levels, inner), stateful)

    axes = {
        "widths": [("least", narrow), ("most", widest), ("mixed", mixed)],
        "read_heads": [("least", r["batch_heads"][0]), ("most", heads_most)],
        "d_v": [("least", points[0]), ("most", points[-1])],
        "tokens": [(str(t), t) for t in token_corners],
        "inner": [("first", inner_least), ("last", inner_most)],
        "sides": [("none", "none"), ("all", "all"), ("mixed", "mixed")],
    }
    keywords = {"widths": "widths", "read_heads": "heads", "d_v": "d_v", "tokens": "tokens", "inner": "inner", "sides": "form"}
    cells = [cell("middle")]
    for axis, corners in axes.items():
        cells += [cell(f"{axis}={label}", **{keywords[axis]: value}) for label, value in corners]
    cells.append(cell("all least", narrow, "none", r["batch_heads"][0], tokens_lo, points[0], inner_least, r["stateful"][0]))
    cells.append(cell("all most", widest, "all", heads_most, token_corners[-1], points[-1], inner_most, r["stateful"][1]))
    seen, out = set(), []
    for c in cells:
        if c[1:] not in seen:
            seen.add(c[1:])
            out.append(c)
    return out


def corner_cells(op: str = "prefill", kernel: str = "") -> list[Cell]:
    """The corner cells of every descriptor of ``op``'s registry that a call of ``kernel`` lies in, a descriptor's together, in
    the registry's order: the active descriptors, and for a KERNEL's own test the owed descriptors that do not wait on it
    (`descriptors/owed`: the cells of a descriptor owed to other kernels are that kernel's to call). The op's own cells,
    ``kernel`` empty, are the active descriptors' alone: its call is refused at an owed descriptor."""
    found = dict(registry.descriptors(kernel=op))
    if kernel:
        found |= {name: data for name, data in registry.owed_descriptors(kernel=op).items() if kernel not in data["owed"]}
    cells: list[Cell] = []
    for name, data in found.items():
        cells += _cells_of(name, _descriptor_ranges(registry.expand(data, op)))
    return cells
