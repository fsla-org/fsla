# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DECODE OP'S SEAM, WITHOUT A DEVICE (fsla/ops/decode.py's ``step``, the extension's decode entry,
docs/specs/kernels/decode.md): the step hands the extension the bundle's own compact rows and plane-major scales, in
the shape the entry admits, its scratch a joint row and an arrival count a write head, and returns the ``[B, 1, H_w, d_v]``
rows the entry wrote. The extension is a recorder here, so a shape the op misreads fails on the host, before a card runs.

Symbols: ``B`` sequences, ``H_w`` write heads, ``G`` read terms per write head, ``H = H_w G`` term planes, ``d_v`` channels.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import fsla
from fsla.operands.quant import tile_shape
from fsla.ops import decode as decode_ops
from fsla.ops.descriptor import Descriptor
from fsla.ops.produce import produce_decode


@pytest.mark.parametrize("routes", [None, SimpleNamespace(tokens=1, compact=True)])
def test_direct_decode_requires_a_route_factors_bundle(routes):
    with pytest.raises(TypeError, match="RouteFactors"):
        fsla.decode_step(routes, None, None)


def _layer_step(logical):
    routing = fsla.Routing(widths=(16,), write=fsla.RoutingTerm((fsla.softmax(),)),
                           read=(fsla.RoutingTerm((fsla.softmax(),)),))
    layer = fsla.FSLA(routing, hidden_size=32, num_heads=2, d_v=logical).double()
    x = torch.ones(1, 1, 32, dtype=torch.float64)
    with torch.no_grad():
        routes, values = produce_decode(x, routing, layer._weights(x))
    return layer, routes, values.to(torch.bfloat16)


@pytest.mark.parametrize("d_v", [0, 1, 2, 3, 7, 10, 13, 33, 63, 65, 95, 97, 127, 129, 136])
def test_direct_decode_refuses_unsupported_widths_before_dispatch(d_v):
    _, routes, _ = _layer_step(8)
    values = torch.empty(1, 1, 2, d_v, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=rf"multiple of 8 up to 128.*d_v={d_v}\b"):
        fsla.decode_step(routes, values, None)


@pytest.mark.parametrize("logical, width", [(width - pad, width) for width in range(8, 129, 8) for pad in (0, 7)])
def test_decode_accepts_the_layer_producers_padded_values_and_state(logical, width):
    layer, routes, values = _layer_step(logical)
    state = layer.new_state(1, values.device)
    assert values.shape == (1, 1, 2, width) and state.shape[-1] == width + 1
    assert not values[..., logical:].count_nonzero()
    decode_ops.validate_context(routes, values, state)
    decode_ops.backing(state, routes, values)


def test_decode_refuses_a_state_with_the_same_head_count_split_across_different_sequences():
    layer, routes, values = _layer_step(32)
    state = fsla.dense_state(layer.routing.topology, order=layer.routing.layout().preferred_order,
                             batch=2, write_heads=1, d_v=32, device=values.device)
    with pytest.raises(ValueError, match=r"state \[B, H_w\]=\(1, 2\).*got \(2, 1\)"):
        fsla.decode_step(routes, values, state)


class _Entry:
    """The extension's decode entry as a recorder: its arguments kept, its output's value ``i`` in storage order ``i``."""

    NAMES = ("out", "state", "joint", "arrivals", "read", "write", "read_scale", "write_scale", "v", "eps", "ctas",
             "descriptor", "dependent")

    def __init__(self):
        self.calls = []

    def decode(self, *args):
        call = dict(zip(self.NAMES, args, strict=True))
        self.calls.append(call)
        call["out"].copy_(torch.arange(call["out"].numel()).view(call["out"].shape))


@pytest.mark.parametrize("widths, read_terms", [((16, 32), 1), ((64, 256), 2), ((256, 256), 4)])
def test_the_step_hands_the_entry_the_compact_rows_and_reads_its_output_by_write_head(monkeypatch, widths, read_terms):
    routing = fsla.Routing(widths=widths, write=fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax())),
                           read=(fsla.RoutingTerm((fsla.softmax(), fsla.entmax(1.5))),) * read_terms)
    torch.manual_seed(5)
    d_v = 16
    layer = fsla.FSLA(routing, hidden_size=32, num_heads=2, d_v=d_v).double()
    x = torch.randn(3, 1, 32, dtype=torch.float64)
    with torch.no_grad():
        routes, values = produce_decode(x, routing, layer._weights(x))
    B, H, H_w = routes.batch, routes.term_planes, routes.write_heads
    assert read_terms * H_w == H and H != 1, "the case tells the term planes from the write heads"

    entry = _Entry()
    monkeypatch.setattr(decode_ops, "extension", lambda: entry, raising=False)
    held = decode_ops.DecodeScratch.build(B * H_w, 32, "cpu")
    descriptor = Descriptor(kernel="decode", device=-1, call=(("stamp", 0),), words=(1, 2, 3))
    launch = decode_ops.build_launch(descriptor, routes, values, torch.empty(0), held)
    y = decode_ops.step(launch)

    (call,) = entry.calls
    for side, heads in (("read", H), ("write", H_w)):
        handed = call[side]
        assert len(handed) == len(widths)
        for level, (rows, block) in enumerate(zip(handed, routes.side(side))):
            assert rows is block.data, f"{side} level {level}: the step handed a copy, not the bundle's own rows"
            assert tuple(rows.shape) == tile_shape(B, heads, 1, widths[level], decode=True), (
                f"{side} level {level}: rows {tuple(rows.shape)} are not the entry's compact law")
        for level, scale in enumerate(call[f"{side}_scale"]):
            assert tuple(scale.shape) == (B, heads, 1), f"{side} level {level}: a scale is not plane-major [B, heads, 1]"
    assert call["v"] is values and call["descriptor"] == [1, 2, 3]

    assert tuple(y.shape) == (B, 1, H_w, d_v)
    assert y is call["out"] and torch.equal(y.float().flatten(), torch.arange(B * H_w * d_v).bfloat16().float())
    assert tuple(call["joint"].shape) == (B * H_w, 32 + decode_ops.ROW_PAD) and tuple(call["arrivals"].shape) == (B * H_w,)
    assert call["ctas"] == 0 and call["eps"] == decode_ops.READOUT_EPS and not call["dependent"]

    # A token sliced out of a multi-sequence chain has a gap between batches.
    token = torch.stack((values, values), dim=1)[:, 0]
    assert not token.is_contiguous()
    strided = decode_ops.build_launch(descriptor, routes, token, launch.state_plane, held)
    assert strided.v is token, "the native operand check must see the original strides"


def test_stamped_step_binds_and_plays_the_same_operands_once(monkeypatch):
    _, routes, values = _layer_step(32)
    descriptor = Descriptor(kernel="decode", device=-1, call=(("stamp", 1),), words=(1, 2, 3))
    held = decode_ops.DecodeScratch.build(2, 32, "cpu")
    launch = decode_ops.build_launch(descriptor, routes, values, torch.empty(0), held)
    events = []
    calls = []

    def hold():
        events.append("hold")
        return True

    def decode(*args):
        events.append("decode")
        calls.append(args)
        if "play" in events:
            args[0].fill_(7)

    entry = SimpleNamespace(decode=decode, fsla_trace_hold=hold,
                            fsla_trace_play=lambda: events.append("play"), fsla_trace_done=lambda: events.append("done"))
    monkeypatch.setattr(decode_ops, "extension", lambda: entry)
    monkeypatch.setattr("fsla.ops._ext.extension", lambda: entry)
    y = decode_ops.step(launch)
    assert events == ["hold", "decode", "play", "decode", "done"]
    bind, play = calls
    assert all(a is b for a, b in zip(bind, play, strict=True))
    assert y is play[0] and torch.all(y == 7)
