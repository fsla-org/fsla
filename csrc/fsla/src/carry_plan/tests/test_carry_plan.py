# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The plan record, mask ownership and range words (docs/specs/kernels/carry_plan/blackwell.md)."""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from csrc.fsla.src.carry_plan.tests.record import check_plan
from fsla.ops._ext import extension
from fsla.ops.carry_plan import bind_plan, plan_carry
from fsla.ops.descriptor import descriptor
from fsla.routing.masks import PREFILL, Masks


def test_round_trip_of_planner_probabilities():
    """All nine lookup columns, all density bytes and distinct banks for all 32 publishing lanes."""
    probe = Path(__file__).resolve().parents[5] / "tests" / "carry_probabilities_probe"
    run = subprocess.run([str(probe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr


def test_read_terms_and_offset_mask_storage_reach_the_launch(monkeypatch):
    misaligned = torch.arange(33, dtype=torch.int32)[1:].reshape(1, 1, 1, 32)
    regular = torch.zeros(1, 1, 1, 16, dtype=torch.int32)
    masks = Masks(PREFILL, ((regular, None), (None, misaligned)), (regular, None))
    density = torch.full((3, 2), 255, dtype=torch.uint8)
    seen = []
    retained = []

    def record(workspace, supplied, planes, slots, widths, *shape):
        assert supplied is density and slots == [0, 5, 8] and widths == [16, 32]
        assert planes[0] is regular and planes[2] is regular
        assert planes[1] is misaligned, "the native alignment check must see the original address"
        assert shape == (2, 1, 1, 72, [123])
        seen.append(workspace)
        retained.append(planes[1])

    monkeypatch.setattr("fsla.ops.carry_plan.extension", lambda: SimpleNamespace(carry_plan=record))
    monkeypatch.setattr("fsla.ops.carry_plan.plan_workspace", lambda *a: torch.empty(256, dtype=torch.uint8))
    out = plan_carry(masks, density, (16, 32), (2, 1), 1, 72, SimpleNamespace(words=(123,)))
    assert len(seen) == 1 and seen[0] is out
    bound, launch = bind_plan(masks, density, (16, 32), (2, 1), 1, 72, SimpleNamespace(words=(123,)))
    launch()
    launch()
    assert retained[1] is retained[2] and all(workspace is bound for workspace in seen[1:])
    with pytest.raises(ValueError, match="read_terms"):
        plan_carry(masks, density, (16, 32), (3, 1), 1, 72, None)
    with pytest.raises(ValueError, match="level"):
        plan_carry(masks, density, (16,), (2, 1), 1, 72, None)


def _call(widths, dv, tokens, batch_terms, order):
    facts = {f"width_bits_{i + 1}": w.bit_length() - 1 for i, w in enumerate(widths)}
    facts.update({f"stored_level_{i + 1}": v + 1 for i, v in enumerate(order)})
    for i in range(len(widths), 4):
        facts[f"width_bits_{i + 1}"] = facts[f"stored_level_{i + 1}"] = 0
    return descriptor(kernel="prefill", device="cuda", serving="carry_plan", levels=len(widths),
                      d_v=dv, tokens=tokens, batch_terms=batch_terms, stateful=0, stamp=0, decay=0, **facts)


def _packed(width, tokens, heads, seed):
    count = heads * ((tokens + 31) // 32) * width
    x = torch.arange(count, dtype=torch.int64)
    bits = ((x * 7 + seed) % 32).int()
    data = ((1 << bits) * ((x + seed) % 5 == 0)).int().view(1, heads, -1, width)
    if tokens % 32:
        data[:, :, -1] &= (1 << (tokens % 32)) - 1
    return data.cuda()


def _check(widths, dv, tokens, density, absent=(), order=None, writers=1):
    depth, read_terms = len(widths), len(density) - 1
    order = tuple(range(depth)) if order is None else order
    heads = (writers * read_terms, writers)
    rows = [tuple(None if (r, i) in absent else _packed(w, tokens, writers, r * depth + i)
                  for i, w in enumerate(widths)) for r in range(read_terms + 1)]
    masks = Masks(PREFILL, tuple(rows[:-1]), rows[-1])
    d = torch.tensor(density, dtype=torch.uint8, device="cuda")
    call = _call(widths, dv, tokens, heads[0], order)
    packed = plan_carry(masks, d, widths, heads, tokens, dv, call).cpu()
    return check_plan(packed, masks, widths, dv, tokens, writers)


@pytest.mark.cuda
@pytest.mark.parametrize("dv", [8, 32, 40, 64, 72, 128])
@pytest.mark.parametrize(("widths", "small_box", "large_box"), [
    ((16,), (16,), (16,)),
    ((256,), (256,), (256,)),
    ((16, 16), (16, 16), (16, 16)),
    ((16, 256), (16, 32), (16, 64)),
    ((256, 256), (32, 16), (64, 16)),
    ((16, 32, 64), (16, 16, 2), (16, 16, 4)),
    ((16, 16, 16, 16), (16, 16, 2, 1), (16, 16, 4, 1)),
])
def test_dense_ties_grow_by_bucket_then_storage_order(widths, small_box, large_box, dv):
    order = tuple(reversed(range(len(widths))))
    box, fold, read, f_order, r_order = _check(widths, dv, 65, [[255] * len(widths)] * 2, order=order)
    assert fold == read == box == (small_box if dv >= 64 else large_box)
    assert f_order == r_order == tuple(reversed(order))


@pytest.mark.cuda
def test_growth_follows_permuted_storage_order_within_each_bucket():
    box, fold, read, f_order, r_order = _check((64, 64, 64), 64, 65, [[255] * 3] * 2, order=(1, 0, 2))
    assert fold == read == box == (16, 2, 16)
    assert f_order == r_order == (2, 0, 1)


@pytest.mark.cuda
def test_higher_reuse_gain_beats_a_lower_growth_bucket():
    box, fold, read, _, _ = _check((256, 16), 64, 65, [[255, 0]] * 2)
    assert box == (256, 2)
    assert fold == read == (256, 1)


@pytest.mark.cuda
@pytest.mark.parametrize("width", [16, 32, 64, 128, 256])
def test_strip_tails_and_all_reduction_widths(width):
    # Strictly favor the inner axis through its limit, then fill the 512-leaf box.
    box, fold, read, _, _ = _check((256, width), 64, 33, [[247, 255]] * 2, writers=3)
    assert fold == read == box == (512 // width, width)


@pytest.mark.cuda
def test_opposing_batch_axes_and_grid_stride():
    """Each side's tile lies on its own dense level and takes that level's whole extent of its own box, one digit of the
    other. The two boxes can differ when the launch supports redistribution."""
    box, fold, read, _, _ = _check((256, 256), 64, 65536, [[3, 255], [255, 3]], writers=2)
    assert fold == (box[0], 1) and read[0] == 1
    assert min(fold[0], read[1]) >= 16


@pytest.mark.cuda
@pytest.mark.parametrize("read_terms", [8, 9, 16])
def test_absent_planes_and_the_density_row_after_the_last_term(read_terms):
    """The write's row follows the terms', on either side of the eight terms a warp's lanes hold one a lane."""
    _check((16, 32, 64, 256), 32, 1, [[0, h, 1, 255] for h in range(read_terms + 1)],
           absent={(2, 0), (3, 1), (7, 2), (read_terms, 3)})


@pytest.mark.cuda
def test_every_plane_absent():
    _check((16, 16), 40, 1, [[0, 0]] * 2, absent={(0, 0), (0, 1), (1, 0), (1, 1)})


@pytest.mark.cuda
def test_descriptor_and_payload_mismatches_are_refused_before_launch():
    call = _call((16,), 64, 32, 1, (0,))
    density = torch.zeros((2, 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match="d_v"):
        plan_carry(Masks(PREFILL, ((None,),), (None,)), density, [16], (1, 1), 32, 32, call)
    with pytest.raises(RuntimeError, match="workspace"):
        extension().carry_plan(torch.zeros(255, dtype=torch.uint8, device="cuda"), density, [], [],
                               [16], 1, 1, 32, 64, list(call.words))


@pytest.mark.cuda
def test_one_cta_range_and_publication():
    _check((16,), 64, 33, [[0], [255]], absent={(0, 0)})
