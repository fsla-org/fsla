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


@pytest.mark.cuda
@torch.no_grad()
def test_decode_from_a_folded_prefix_matches_the_stream_ordered_step():
    """The layer chains producer and decode. The reference orders them on the stream and projects the logical channels."""
    torch.manual_seed(7430)
    routing = fsla.Routing(topology=(16, 16), write=fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax())),
                           read=(fsla.RoutingTerm((fsla.softmax(), fsla.entmax(1.5))),) * 2)
    layer = fsla.FSLA(routing, hidden_size=256, num_heads=2, d_v=45).cuda().eval()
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
