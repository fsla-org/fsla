# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""One token through the layer on a state populated by the producer and the carry fold."""

import pytest
import torch

import fsla
from fsla.ops.carry import carry
from fsla.ops.prefill import PrefillContext, descriptor_of
from fsla.ops.produce import produce_decode, produce_prefill
from fsla.state_format import bytes_equal
from tests.integration.stream_discipline import (
    allocator_pressure,
    assert_capture_rejoins,
    assert_recorded_on,
    record_stream_spy,
)


@pytest.mark.requires_kernel("carry")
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
    routes, values, masks, density = produce_prefill(prefix, layer.routing, layer._weights(prefix))
    call = descriptor_of(PrefillContext(routes, values, masks, density, state=state), serving="carry")
    carry(routes, values, masks, density, call, state_out=state._plane)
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
        expected = torch.nn.functional.linear(logical, layer.state_dict()["o_proj.weight"])
        torch.testing.assert_close(actual, expected)
        assert bytes_equal(state._plane, serial._plane)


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
    from fsla.ops import decode as decode_ops

    routing = fsla.Routing(topology=(16, 16), write=fsla.RoutingTerm((fsla.softmax(),) * 2),
                           read=(fsla.RoutingTerm((fsla.softmax(),) * 2),))
    layer = fsla.FSLA(routing, hidden_size=256, num_heads=2, d_v=32).cuda().eval()
    token = torch.randn(1, 1, 256, device="cuda", dtype=torch.bfloat16)
    routes, values = produce_decode(token, routing, layer._weights(token))
    state = layer.new_state(1, token.device)
    fsla.decode_step(routes, values, state)
    serial = state.clone()
    expected, _ = fsla.decode_step(routes, values, serial)
    descriptor = decode_ops.descriptor_of(routes, values, state)
    scratch = decode_ops.scratch(state, descriptor, 2, 32, token.device)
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
def test_cold_capture_keeps_uninitialized_scratch_private_until_eager_decode():
    assert_capture_rejoins("""
        import fsla
        from fsla.ops import decode as decode_ops
        from fsla.ops.produce import produce_decode
        from fsla.state_format import bytes_equal
        from tests.integration.stream_discipline import allocator_pressure

        term = fsla.RoutingTerm((fsla.softmax(),) * 2)
        routing = fsla.Routing(topology=(16, 16), write=term, read=(term,))
        layer = fsla.FSLA(routing, hidden_size=256, num_heads=1, d_v=32).cuda().eval()
        token = torch.randn(1, 1, 256, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            routes, values = produce_decode(token, routing, layer._weights(token))
            reference = layer.new_state(1, token.device)
            state = layer.new_state(1, token.device)
            expected, _ = fsla.decode_step(routes, values, reference)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured, _ = fsla.decode_step(routes, values, state)
            assert state not in decode_ops._SCRATCH
            eager, _ = fsla.decode_step(routes, values, state)
            torch.testing.assert_close(eager, expected)
            assert state in decode_ops._SCRATCH
            assert bytes_equal(state._plane, reference._plane)
            state._plane.zero_()
            origin = torch.cuda.current_stream()
            consumer = torch.cuda.Stream()
            consumer.wait_stream(origin)
            with torch.cuda.stream(consumer):
                torch.cuda._sleep(5_000_000)
                graph.replay()
            allocator_pressure()
            origin.wait_stream(consumer)
            torch.testing.assert_close(captured, expected)
            assert bytes_equal(state._plane, reference._plane)
        print("OK")
    """)


@pytest.mark.cuda
@torch.no_grad()
def test_output_projection_uses_bf16_under_cuda_fp16_autocast():
    term = fsla.RoutingTerm((fsla.softmax(),) * 2)
    routing = fsla.Routing(topology=(16, 16), write=term, read=(term,))
    layer = fsla.FSLA(routing, hidden_size=256, num_heads=1, d_v=32).cuda().eval()
    layer.o_proj.weight.fill_(1)
    x = torch.full((1, 1, 32), 4096.0, device="cuda", dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.float16):
        y = layer.o_proj.project(x, torch.float32)
    assert y.dtype == torch.float32 and torch.equal(y, torch.full_like(y, 131072.0))
