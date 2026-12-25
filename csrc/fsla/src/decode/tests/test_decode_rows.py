# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Replay the step's block addressing against both producer layouts on the host (docs/specs/kernels/decode.md)."""
from __future__ import annotations

import pytest
import torch

import fsla
from fsla.ops.produce import produce_decode
from fsla.routing.quant import TILE_TOKENS
from tests.conftest import reference_produce


def _row_at(flat: list[int], data: torch.Tensor, b: int, h: int, d: int) -> int:
    """Decode has exactly one contiguous row per plane."""
    return flat[(b * data.shape[1] + h) * data.shape[3] + d]


def _step_digits(block) -> torch.Tensor:
    """A level-side's digits as the step reads them, ``[B, 1, heads, width]``: every one by ``_row_at``."""
    B, heads = block.data.shape[:2]
    flat = block.data.reshape(-1).tolist()
    return torch.tensor([[[_row_at(flat, block.data, b, h, d) for d in range(block.width)] for h in range(heads)]
                         for b in range(B)], dtype=torch.uint8).unsqueeze(1)


@pytest.mark.parametrize("widths, read_terms", [((13, 35), 1), ((64, 256), 2), ((256, 256), 4)])
def test_the_steps_row_address_reads_the_bundles_stored_digits(widths, read_terms):
    routing = fsla.Routing(topology=widths, write=fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax())),
                           read=(fsla.RoutingTerm((fsla.softmax(), fsla.entmax(1.5))),) * read_terms)
    torch.manual_seed(3)
    layer = fsla.FSLA(routing, hidden_size=32, num_heads=2, d_v=16).double()
    x = torch.randn(3, 1, 32, dtype=torch.float64)
    with torch.no_grad():
        routes, values, _masks = reference_produce(layer, x)
        compact, token = produce_decode(x, routing, layer._weights(x))
    assert torch.equal(token, values)
    assert compact.compact and not routes.compact
    for side in ("read", "write"):
        for level, block in enumerate(routes.side(side)):
            digits = block.data[:, :, :1].transpose(1, 2)
            packed = compact.side(side)[level]
            assert block.data.shape[-2] == TILE_TOKENS
            assert packed.data.shape == (*block.data.shape[:-2], 1, block.width)
            assert packed.data.untyped_storage().nbytes() == x.shape[0] * block.planes * block.width
            assert torch.equal(packed.data, block.data[..., :1, :])
            assert torch.equal(packed.scale, block.scale)
            assert torch.equal(_step_digits(packed), digits)
            assert torch.equal(packed.dequantized(), block.dequantized())
            assert torch.equal(digits, block.rows()), f"{side} level {level}: the step's address reads another digit"
            assert int((digits != 0).sum()) > 0, f"{side} level {level}: the check reads a nonzero digit"
    with pytest.raises(ValueError, match="requires compact routing rows"):
        fsla.decode_step(routes, values.bfloat16(), layer.new_state(3, values.device))
    with pytest.raises(ValueError, match="same number of stored token rows"):
        type(routes)(routes.topology, compact.read, routes.write)
    with pytest.raises(ValueError, match="one token"):
        produce_decode(x.expand(-1, 2, -1), routing, layer._weights(x))
