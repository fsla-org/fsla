# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Prefill, extend and decode one sequence on a B200."""

import torch

import fsla


@torch.no_grad()
def main() -> None:
    torch.manual_seed(7)
    routing = fsla.Routing(
        widths=(16, 16),
        write=fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax())),
        read=(fsla.RoutingTerm((fsla.softmax(), fsla.entmax(1.5))),),
    )
    layer = fsla.FSLA(routing, hidden_size=256, num_heads=2, d_v=32).cuda().eval()
    prompt = torch.randn(1, 65, 256, device="cuda", dtype=torch.bfloat16)
    extension = torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16)
    token = torch.randn(1, 1, 256, device="cuda", dtype=torch.bfloat16)

    state = layer.new_state(batch=1, device="cuda")
    continuation = fsla.LayerContinuation(state=state)
    for inputs in (prompt, extension, token):
        output, continuation = layer(inputs, continuation=continuation)
        assert output.shape == inputs.shape
        assert output.dtype == torch.bfloat16 and torch.isfinite(output).all()
        assert continuation.state is state
    print("Stateful layer passed")


if __name__ == "__main__":
    main()
