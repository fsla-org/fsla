# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Carry scan allocations, projection strips and exact contraction support."""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from csrc.fsla.src.carry_backward_plan.tests.oracle_pair import _support, decode_plan, projected_words
from fsla.operands.masks import PREFILL, WORD_BITS, Masks, pack_tokens
from fsla.ops import backward
from fsla.ops.carry_plan import plan_carry
from fsla.ops.descriptor import descriptor, level_facts, order_facts
from fsla.topology import Topology


def test_plan_record_round_trip():
    probe = Path(__file__).resolve().parents[5] / "tests" / "carry_backward_plan_probe"
    output = subprocess.check_output([str(probe)], timeout=60, text=True)
    seen = set()
    for line in output.splitlines():
        (d, s, v, f, a, reverse, w, destinations, shards, arena, deposit, seeds, selectors,
         backup, end, port, mass, result, stride, tensor_end) = map(int, line.split())
        seen.add((d, s, v, f, a, reverse))
        n, banks = min(f, 2 * s), 128 // s
        assert destinations == -(-v // (n * banks))
        assert w == (4 if destinations >= 4 else 2)
        assert shards == min(w, banks)
        assert arena == (106 if s == 32 else 98) * 1024
        panel = 32 * n * banks if n == 128 else 128 * n
        assert deposit == 2 * panel + 64 * (32 * (d - 1) + max(32, min(a, n * banks // 4)))
        assert seeds == arena + w * (4096 * d + (deposit if w == 2 else 0))
        assert selectors == max(arena + w * deposit, seeds + shards * 256 * s)
        assert backup == selectors + reverse * w * 1024
        assert end == backup + (8 * v if reverse and w == 4 else 0) <= 224 * 1024
        assert port == 264
        assert mass == (port + 16 * w if reverse else 480)
        assert result == (port if w == 4 else port + 16 * w + reverse * 8 * destinations)
        if reverse:
            assert stride == s + 8 + (32 if result + shards * (s + 40) <= 512 else 16)
            assert tensor_end == max(result + shards * stride, mass + destinations * 8) <= 512
        else:
            assert stride * w == 128 and result + stride * w <= mass
            assert tensor_end == mass + 32 == 512
    assert len(seen) == 430


def test_single_bit_transpose():
    bits = torch.eye(512, dtype=torch.bool).view(1, 512 * 32, 1, 16)
    source = pack_tokens(bits)
    lanes = torch.arange(16, dtype=torch.int32)
    expected = (bits.view(512, 2, 16, 16).int() << lanes).sum(-1).int()
    exact = expected[:, 0] | (expected[:, 1] << 16)
    _support(exact, source)
    with pytest.raises(AssertionError):
        _support(exact.roll(1, 1), source)


def _fixture(widths, logical, channels, heads, terms, consumer, *, dense=False):
    topo = Topology(widths)
    tokens = -(-logical // 64) * 64
    device = torch.device("cuda", torch.cuda.current_device())
    routes = SimpleNamespace(topology=topo, tokens=tokens, batch=1, write_heads=heads, read_terms=terms, device=device)
    rows = [[None] * topo.D for _ in range(terms + 1)]
    if not dense:
        for row in range(terms + 1):
            if topo.D == 1 and (row == terms) != (consumer == "write"):
                continue
            level = row % topo.D
            width = topo.padded_widths[level]
            idx = torch.arange(tokens * heads * width).view(1, tokens, heads, width)
            bits = (idx * 17 + row) % 37 < 5
            bits[:, logical:] = False
            bits[..., widths[level]:] = False
            rows[row][level] = pack_tokens(bits).to(device)
    masks = Masks(PREFILL, tuple(map(tuple, rows[:-1])), tuple(rows[-1]))
    density = torch.arange(heads * (terms + 1) * topo.D).view(1, heads, terms + 1, -1).byte().to(device)
    return SimpleNamespace(routes=routes, masks=masks, density=density, values=torch.empty(channels, device=device))


def _check(made, logical, consumer):
    r = made.routes
    widths = r.topology.padded_widths
    order = tuple(reversed(range(len(widths))))
    opts = dict(logical_tokens=logical, consumer=consumer, order=order)
    space = backward.plan_workspace(made, **opts)
    projected = []
    for rows in (made.masks.read, (made.masks.write,)):
        projected.append(sum(width for j, width in enumerate(widths) if any(row[j] is not None for row in rows))
                         * len(rows))
    digits = sum(projected) + projected[int(consumer == "write")]
    assert space.numel() == r.write_heads * (256 + 4 * (r.tokens // WORD_BITS) * digits)
    assert space.data_ptr() % 128 == 0
    launch = backward.bind_carry_backward_plan(made, space, **opts)
    for poison in (0xA5, 0x5A):
        space.fill_(poison)
        launch()
        packed = space.cpu()
        spans = decode_plan(packed, made, consumer, logical)
        assert torch.equal(torch.stack([s.words for s in spans]), projected_words(made, logical, consumer, spans))
        if consumer == "read":
            heads = (r.write_heads * r.read_terms, r.write_heads)
            dv = made.values.shape[-1]
            desc = descriptor(kernel="prefill", device=r.device, serving="carry_plan",
                              d_v=dv, tokens=r.tokens, batch_terms=heads[0], stateful=0, stamp=0,
                              **level_facts("prefill", widths),
                              **order_facts("prefill", order))
            old = plan_carry(made.masks, made.density, widths, heads, r.tokens, dv, desc).cpu()
            for writer in range(r.write_heads):
                for pos, size in ((0, 2 * len(widths)), (8, 2 * len(widths)), (16, 2 * len(widths)),
                                  (24, len(widths)), (28, 2 * len(widths)), (36, len(widths)), (40, 4), (48, 24)):
                    a, b = writer * 128 + pos, writer * 256 + pos
                    assert torch.equal(old[a:a + size], packed[b:b + size])
        made.density.bitwise_not_()
        for mask in made.masks.tensors():
            mask.zero_()


@pytest.mark.cuda
def test_one_cta_projection():
    for consumer in ("read", "write"):
        for logical in (47, 65):
            _check(_fixture((16,), logical, 32, 1, 1, consumer), logical, consumer)


@pytest.mark.cuda
@pytest.mark.parametrize("consumer", ["read", "write"])
@pytest.mark.parametrize(("widths", "logical", "dv", "terms", "dense"), [
    ((256, 16), 4097, 64, 16, False),
    ((17, 32), 4095, 40, 3, False),
    ((16, 32, 64, 128), 65, 72, 16, False),
    ((16, 64, 32), 4096, 64, 1, True),
    ((15, 33), 4097, 128, 2, False),
])
def test_distinct_writers_and_tails(widths, logical, dv, terms, dense, consumer):
    _check(_fixture(widths, logical, dv, 2, terms, consumer, dense=dense), logical, consumer)


@pytest.mark.cuda
def test_plan_binding_refuses_invalid_geometry_and_slots():
    from fsla.ops._ext import extension

    made = _fixture((17, 16), 65, 64, 2, 3, "read")
    opts = dict(order=(1, 0), logical_tokens=65, consumer="read")
    space = backward.plan_workspace(made, **opts)
    launch = backward.bind_carry_backward_plan(made, space, **opts)
    _, density, masks, slots, widths, consumer, words = launch.args
    query = extension().carry_backward_plan_bytes
    geometry = density.device.index, [3, 2], widths, consumer, words
    assert tuple(query(*geometry)) == (space.numel(), 128)
    for extra in (127, 128, 4096):
        assert tuple(query(*geometry, space.numel() + extra)) == (space.numel(), 128)
    for allowance in (-1, 0, space.numel(), space.numel() + 126):
        with pytest.raises(RuntimeError, match="allowance below minimum"):
            query(*geometry, allowance)
    with pytest.raises(RuntimeError, match="slot order"):
        extension().carry_backward_plan(space, density, masks[::-1], slots[::-1], widths, consumer, words)
    with pytest.raises(RuntimeError, match="repeated"):
        extension().carry_backward_plan(space, density, masks, [slots[0]] * len(slots), widths, consumer, words)
    with pytest.raises(RuntimeError, match="workspace"):
        extension().carry_backward_plan(space[:-1], density, masks, slots, widths, consumer, words)
    with pytest.raises(RuntimeError, match="logical width"):
        extension().carry_backward_plan(space, density, masks, slots, [16, 16], consumer, words)
    with pytest.raises(RuntimeError, match="mask bits"):
        extension().carry_backward_plan_bytes(density.device.index, [4, 0], widths, consumer, words)
    made.masks = Masks(PREFILL, made.masks.read[:-1], made.masks.write)
    with pytest.raises(ValueError, match="Masks.read"):
        backward.plan_workspace(made, **opts)
