# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DECODE STEP'S BYTES AND ITS WORK QUEUE (docs/specs/kernels/decode.md), on a card: the step stores only the leaves
the write side touches (every other leaf's bytes the entry's, exactly); a leaf has one depositing lane group whatever CTAs
visit its head, so the plane is byte-identical under every forced CTA count; and the head's published positions are the
touched set's, as the host enumerates it over the read union. Each on central decode cells (`measure.cells.decode.step`).
The step against the oracle is decode's arms (`csrc/fsla/src/decode/tests/oracle_pair.py`)."""
from __future__ import annotations

import pytest
import torch

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.requires_kernel("decode"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the decode step is a CUDA kernel"),
]

#: the one-step cells at d_v 64 (the step's cases: their widths, live digits and declared orders)
STEPS = (
    "decode-alt-k16-256x256-carried-h2-s7201",
    "decode-alt-k4-64x64-carried-h2-s7202",
    "decode-dense-16x16-carried-h2-s7203",
    "decode-w.zero.zero-r.zero.zero-16x16-carried-h2-s7204",
    "decode-w.k2.dense.k3.dense-r.dense.k2.dense.k5-16x16x16x16-carried-h2-s7205",
    "decode-w.dense.k3-r.dense.dense-16x64-carried-o01-h2-s7206",
    "decode-w.k4.dense-r.zero.zero-64x64-carried-h2-s7207",
    "decode-w.zero.zero-r.dense.k4-64x64-carried-o01-h2-s7208",
    "decode-w.k5-r.k40-256-carried-h2-s7209",
    "decode-w.k3.k5-r.k7.k2-64x64-carried-h2-s7210",
    "decode-w.k2.dense.k4-r.dense.k3.dense-16x32x16-carried-h2-s7211",
)
#: the grouped cells at G 4 and 8, d_v 64 (heads alike, each its draw, heads disagreeing, nothing read)
GROUPED = (
    "decode-alt-k16-256x256-q4-carried-h2-s7221",
    "decode-alt-k16-256x256-q8-carried-h2-s7221",
    "decode-w.k2.dense.k3.dense-r.dense.k2.dense.k5-r.k3.dense.k2.dense-16x16x16x16-q4-carried-o1230-h2-s7222",
    "decode-w.k2.dense.k3.dense-r.dense.k2.dense.k5-r.k3.dense.k2.dense-16x16x16x16-q8-carried-o1230-h2-s7222",
    "decode-w.k4.dense-r.dense.k4-r.k4.dense-64x64-q4-carried-o10-h2-s7223",
    "decode-w.k4.dense-r.dense.k4-r.k4.dense-64x64-q8-carried-o10-h2-s7223",
    "decode-w.k4.dense-r.zero.zero-64x64-q4-carried-o10-h2-s7224",
    "decode-w.k4.dense-r.zero.zero-64x64-q8-carried-o10-h2-s7224",
    "decode-w.k3.k5-r.k7.k2-64x64-q4-carried-o10-h2-s7225",
    "decode-w.k3.k5-r.k7.k2-64x64-q8-carried-o10-h2-s7225",
)
#: three sequences of the step's cases, the plane under every forced CTA count
CTA_COUNTS = (
    "decode-alt-k16-256x256-carried-h2-s7231",
    "decode-w.k3.k5-r.k7.k2-64x64-carried-h2-s7232",
    "decode-w.k2.dense.k3.dense-r.dense.k2.dense.k5-16x16x16x16-carried-h2-s7233",
    "decode-w.k4.dense-r.dense.k4-r.k4.dense-64x64-q4-carried-o10-h2-s7234",
    "decode-w.k4.dense-r.dense.k4-r.k4.dense-64x64-q8-carried-o10-h2-s7234",
)


def _step(name):
    from measure.cells import by_name
    from measure.cells.decode import step

    return step(by_name(name))


def _launch(routes, values, state):
    from fsla.engine import decode_step as engine

    descriptor, held, plane = engine.prepare(routes, values, state)
    return engine.build_launch(descriptor, routes, values, plane, held), held


def test_a_leaf_not_written_keeps_its_bytes():
    """The step stores only the leaves the write side touches: every other leaf's bytes are the entry's, exactly."""
    import fsla
    from fsla.ops.state_format import decode_pages

    routes, values, state = _step("decode-alt-k4-64x64-carried-h2-s7202")
    before = state._entry(routes, d_v=64).clone()
    fsla.decode_step(routes, values, state)
    after = decode_pages(state._entry(routes, d_v=64), 64)
    entry = decode_pages(before, 64)
    write = routes.dequantized()[1]
    live = [(w.reshape(-1, w.shape[-1]) != 0) for w in write]
    written = (live[0][:, :, None] & live[1][:, None, :]).reshape(live[0].shape[0], -1, 16)
    assert torch.equal(after[~written], entry[~written])


@pytest.mark.parametrize("name", CTA_COUNTS)
def test_the_state_is_the_same_bytes_under_every_cta_count(name):
    """A leaf has one depositing lane group whatever CTAs visit its head, so the plane is byte-identical."""
    from fsla.ops import decode as bodies
    from fsla.ops.state_format import bytes_equal

    planes = []
    for ctas in (None, 1, 3, 7, 200):
        routes, values, state = _step(name)
        launch, _ = _launch(routes, values, state)
        bodies.step(launch, ctas=ctas)
        planes.append(state._entry(routes, d_v=64).clone())
    for plane in planes[1:]:
        assert bytes_equal(plane, planes[0])


def _positions(routes, state, d_v):
    """The host's count of the head's positions: the terms over the storage levels (decode_kernel.md#terms), a whole term's
    atoms one a position, a pieces term's `32 / (DV / 8)` atoms a position."""
    fmt = state.format
    groups = 32 // (fmt.DV // 8)
    order = fmt.order
    D = len(order)
    read, write = routes.read_rows, routes.write_rows
    read_terms = routes.read_terms
    out = []
    for bh in range(routes.batch * routes.write_heads):
        b, hw = divmod(bh, routes.write_heads)
        w = [set(torch.nonzero(write[l][b, 0, hw]).flatten().tolist()) for l in order]
        #: the read union over the write head's G term planes (the ruled first form)
        terms = slice(hw * read_terms, (hw + 1) * read_terms)
        u = [set(torch.nonzero(read[l][b, 0, terms].amax(0)).flatten().tolist()) for l in order]
        total = 0
        for t in range(D + 1):
            units, whole = 1, True
            for k in range(D):
                kind = "W" if t == 0 else "UW" if k < t - 1 else "UnW" if k == t - 1 else "U"
                keep = {"W": w[k], "UW": u[k] & w[k], "UnW": u[k] - w[k], "U": u[k]}[kind]
                if k < D - 1:
                    units *= len(keep)
                else:
                    runs = {d // 16 for d in keep}
                    units *= len(runs)
                    whole = all(all(16 * r + x in keep for x in range(16)) for r in runs)
            total += units if whole else -(-units // groups)
        out.append(total)
    return out


@pytest.mark.parametrize("name", STEPS)
def test_the_heads_positions_are_the_touched_sets(name):
    from fsla.ops import decode as bodies

    routes, values, state = _step(name)
    launch, held = _launch(routes, values, state)
    bodies.step(launch)
    bh_w = routes.batch * routes.write_heads
    assert held.queue[2 * bh_w:3 * bh_w].tolist() == _positions(routes, state, 64)
    assert held.queue[:2 * bh_w].tolist() == [0] * (2 * bh_w), "the head's claims and visits are reset"
    assert held.queue[3 * bh_w:].tolist() == [0, 0], "the cursor and the exit count are reset"


@pytest.mark.parametrize("name", GROUPED)
def test_a_grouped_heads_positions_are_the_unions_touched_set(name):
    from fsla.ops import decode as bodies

    routes, values, state = _step(name)
    launch, held = _launch(routes, values, state)
    bodies.step(launch)
    bh_w = routes.batch * routes.write_heads
    assert held.queue[2 * bh_w:3 * bh_w].tolist() == _positions(routes, state, 64)
