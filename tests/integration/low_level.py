# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Supply custom routing and raw values to prefill and decode on a B200."""

import torch
from torch.nn.functional import pad

import fsla


@torch.no_grad()
def main() -> None:
    torch.manual_seed(7)
    topology = fsla.Topology(widths=(16, 16))
    tokens, channels = 65, 32
    extra = -tokens % 64
    values = torch.randn(1, tokens, 1, channels, device="cuda", dtype=torch.bfloat16)
    levels = tuple(torch.rand(1, tokens, 1, width, device="cuda") for width in topology.widths)
    padded = tuple(pad(level, (0, 0, 0, 0, 0, extra)) for level in levels)
    routes = fsla.RouteFactors.from_levels(topology, read=padded, write=padded)
    masks, density = fsla.masks_and_density(routes)
    state = fsla.dense_state(topology, batch=1, write_heads=1, d_v=channels, device="cuda")
    physical, returned = fsla.prefill(routes, pad(values, (0, 0, 0, 0, 0, extra)), masks, density, state=state)
    assert returned is state and physical.shape == (1, tokens + extra, 1, channels)
    output = physical[:, :tokens]
    assert output.shape == values.shape and output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()

    step = tuple(torch.rand(1, 1, 1, width, device="cuda") for width in topology.widths)
    compact = fsla.RouteFactors.from_levels(topology, read=step, write=step, decode=True)
    token = torch.randn(1, 1, 1, channels, device="cuda", dtype=torch.bfloat16)
    output, returned = fsla.decode_step(compact, token, state)
    assert returned is state and output.shape == token.shape
    assert output.dtype == torch.bfloat16 and torch.isfinite(output).all()
    print("Low-level inference passed")


if __name__ == "__main__":
    main()
