# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""One token through the layer on a state populated by the producer and the carry fold."""

import pytest
import torch

import fsla
from fsla.engine.prefill_call import PrefillContext, descriptor_of
from fsla.ops.carry import fold
from fsla.ops.produce import produce_decode
from fsla.ops.state_format import bytes_equal
from tests.integration.stream_discipline import (
    OrderingSpy,
    allocator_pressure,
    assert_capture_rejoins,
    assert_recorded_on,
    record_stream_spy,
)


@pytest.mark.cuda
@pytest.mark.parametrize("width", [45, 65, 96, 97, 128])
@torch.no_grad()
def test_decode_from_a_folded_prefix_matches_the_stream_ordered_step(width):
    """The layer chains producer and decode. The reference orders them on the stream and projects the logical channels."""
    torch.manual_seed(7430)
    routing = fsla.Routing(topology=(16, 16), write=fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax())),
                           read=(fsla.RoutingTerm((fsla.softmax(), fsla.entmax(1.5))),) * 2)
    layer = fsla.FSLA(routing, hidden_size=256, num_heads=2, d_v=width).cuda().eval()
    prefix = torch.randn(1, 256, 256, device="cuda", dtype=torch.bfloat16)
    state = layer.new_state(1, prefix.device)
    routes, values, masks, density = layer._produce(prefix)
    call = descriptor_of(PrefillContext(routes, values, masks, density, state=state), serving="carry")
    fold(routes, values, masks, density, call, state_out=state._plane)
    assert torch.count_nonzero(state._plane)
    serial = layer.new_state(1, prefix.device)
    serial._plane.copy_(state._plane)
    continuation = fsla.LayerContinuation(state=state)
    for token in torch.randn(3, 1, 1, 256, device="cuda", dtype=torch.bfloat16):
        actual, continuation = layer(token, continuation=continuation)
        assert continuation.state is state
        factors, v = produce_decode(token, routing, layer._weights(token))
        y, _ = fsla.decode_step(factors, v, serial)
        logical = y[..., :layer.d_v].flatten(2)
        expected = torch.nn.functional.linear(logical, layer.o_proj.weight.bfloat16())
        torch.testing.assert_close(actual, expected)
        assert bytes_equal(state._plane, serial._plane)


@pytest.mark.cuda
@torch.no_grad()
def test_inference_copy_waits_for_the_cast_and_padding(monkeypatch):
    """A second sequence can see the cache entry while the first stream is still forming it."""
    from fsla._inference_copy import InferenceCopy

    source = torch.randn(256, 45, device="cuda")
    expected = torch.nn.functional.pad(source.bfloat16(), (0, 3))
    cache = InferenceCopy(lambda w: torch.nn.functional.pad(w, (0, 3)))
    writer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    writer.wait_stream(torch.cuda.current_stream())
    reader.wait_stream(torch.cuda.current_stream())
    order = OrderingSpy()
    order.watch(monkeypatch, torch.cuda.Stream, "record_event")
    order.watch(monkeypatch, torch.cuda.Stream, "wait_event")
    order.watch(monkeypatch, torch.Tensor, "clone")
    with record_stream_spy(monkeypatch) as recorded:
        with torch.cuda.stream(writer):
            torch.cuda._sleep(5_000_000)
            first = cache(source, torch.bfloat16)
        with torch.cuda.stream(reader):
            second = cache(source, torch.bfloat16)
            actual = second.clone()
    order.assert_between("record_event", "wait_event", "clone")
    assert second is first
    assert_recorded_on(recorded, [id(second)], reader, what="padded weight")
    del cache, first, second
    with torch.cuda.stream(writer):
        allocator_pressure()
    torch.cuda.current_stream().wait_stream(reader)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.cuda
@torch.no_grad()
def test_two_sequences_share_a_cold_layer_across_streams():
    """The second sequence must see complete routing, padded value and output weights."""
    routing = fsla.Routing(topology=(16, 16), write=fsla.RoutingTerm((fsla.softmax(),) * 2),
                           read=(fsla.RoutingTerm((fsla.softmax(),) * 2),))
    layer = fsla.FSLA(routing, hidden_size=256, num_heads=2, d_v=45).cuda().eval()
    tokens = torch.randn(2, 1, 1, 256, device="cuda", dtype=torch.bfloat16)
    states = [layer.new_state(1, tokens.device) for _ in range(3)]
    origin = torch.cuda.current_stream()
    writer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    writer.wait_stream(origin)
    reader.wait_stream(origin)
    with torch.cuda.stream(writer):
        torch.cuda._sleep(10_000_000)
        layer(tokens[0], continuation=fsla.LayerContinuation(state=states[0]))
    with torch.cuda.stream(reader):
        actual, _ = layer(tokens[1], continuation=fsla.LayerContinuation(state=states[1]))
    origin.wait_stream(writer)
    origin.wait_stream(reader)
    expected, _ = layer(tokens[1], continuation=fsla.LayerContinuation(state=states[2]))
    torch.testing.assert_close(actual, expected)
    assert bytes_equal(states[1]._plane, states[2]._plane)


@pytest.mark.cuda
@torch.no_grad()
def test_decode_handoff_keeps_hidden_allocations_alive(monkeypatch):
    """A caller can release a sequence after ordering its last step on another stream."""
    from fsla.engine import decode_step

    routing = fsla.Routing(topology=(16, 16), write=fsla.RoutingTerm((fsla.softmax(),) * 2),
                           read=(fsla.RoutingTerm((fsla.softmax(),) * 2),))
    layer = fsla.FSLA(routing, hidden_size=256, num_heads=2, d_v=32).cuda().eval()
    token = torch.randn(1, 1, 256, device="cuda", dtype=torch.bfloat16)
    routes, values = produce_decode(token, routing, layer._weights(token))
    state = layer.new_state(1, token.device)
    fsla.decode_step(routes, values, state)
    serial = state.clone()
    expected, _ = fsla.decode_step(routes, values, serial)
    descriptor = decode_step.descriptor_of(routes, values, state)
    scratch = decode_step.scratch(state, descriptor, 2, 32, token.device)
    ids = [id(state._plane), id(scratch.joint), id(scratch.arrivals)]
    reader = torch.cuda.Stream()
    reader.wait_stream(torch.cuda.current_stream())
    with record_stream_spy(monkeypatch) as recorded, torch.cuda.stream(reader):
        torch.cuda._sleep(5_000_000)
        actual = fsla.decode_step(routes, values, state)[0]
    del state, scratch
    allocator_pressure()
    torch.cuda.current_stream().wait_stream(reader)
    for tid in ids:
        assert_recorded_on(recorded, [tid], reader, what="decode state or scratch")
    torch.testing.assert_close(actual, expected)


@pytest.mark.cuda
def test_cold_weight_capture_does_not_publish_graph_storage():
    assert_capture_rejoins("""
        from fsla._inference_copy import InferenceCopy
        cache = InferenceCopy()
        w = torch.ones(256, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = cache(w, torch.bfloat16)
        eager = cache(w, torch.bfloat16)
        assert eager is not captured
        graph.replay()
        torch.testing.assert_close(captured, eager)
        print("OK")
    """)
