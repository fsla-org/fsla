# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Differentiate a stateless sequence through FSLA on a B200."""

import torch

import fsla


def main() -> None:
    torch.manual_seed(7)
    routing = fsla.Routing(
        widths=(16, 16),
        write=fsla.RoutingTerm((fsla.entmax(2), fsla.softmax())),
        read=(fsla.RoutingTerm((fsla.softmax(), fsla.entmax(2))),),
    )
    layer = fsla.FSLA(routing, hidden_size=256, num_heads=2, d_v=32).cuda().train()
    inputs = torch.randn(1, 65, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    output, continuation = layer(inputs)
    assert continuation.state is None and output.shape == inputs.shape
    loss = output.float().square().mean()
    loss.backward()
    for tensor in (inputs, *layer.parameters()):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
    assert inputs.grad.any()
    print("Stateless backward passed")


if __name__ == "__main__":
    main()
