# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""End-to-end prefill training subjects through the public layer and first-order autograd."""
from __future__ import annotations

import torch
from fsla_devtools.cells.streams import Stream

from measure.cells.layer import seeded_layer
from measure.subjects import Launch


@torch.enable_grad()
def build(fx: dict, *, phase: str) -> Launch:
    """One untimed public forward verifies the training path and prepares the backward-only graph."""
    cell = fx["cell"]
    x = fx["x"][:, :cell.tokens].detach().clone(memory_format=torch.contiguous_format).requires_grad_()
    # Build fresh trainable parameters rather than changing the shared inference fixture's frozen weights.
    layer = fx["training_layer"] = seeded_layer(cell, x.device, bias=True).train()
    targets = (x, *layer.parameters())

    def forward():
        y, continuation = layer(x)
        if continuation.state is not None or y.shape != x.shape or y.grad_fn is None:
            raise RuntimeError("a training subject requires a stateless differentiable layer output")
        return y

    initial = forward()
    if phase == "forward":
        return Launch(call=torch.enable_grad()(forward), inputs=(x,))

    dy = torch.randn(initial.shape, generator=Stream.QUERY.generator(cell.seed, x.device),
                     device=x.device, dtype=initial.dtype)

    @torch.enable_grad()
    def pullback(y, retain):
        return torch.autograd.grad(y, targets, grad_outputs=dy, retain_graph=retain)

    if phase == "backward":
        return Launch(call=lambda: pullback(initial, True), inputs=(x, dy), outputs=(initial,))
    if phase != "step":
        raise ValueError(f"unknown training phase {phase!r}")

    @torch.enable_grad()
    def step():
        y = forward()
        return y, *pullback(y, False)

    return Launch(call=step, inputs=(x, dy))


def describe(subject, fx: dict, launch: Launch, selections: list) -> tuple[Launch, dict]:
    """Record the public eager call's selection. Warm-up and capture must keep those cuts."""
    from dataclasses import asdict, replace

    from fsla_devtools.cells.streams import PROTOCOL
    from fsla_devtools.timing.memory import inventory

    from fsla.execution.memory import training_bytes
    from measure.forward_facts import _consistent, _plan, oracle_requirement

    if len(selections) != 1:
        raise RuntimeError("a training subject must select one whole-call strategy")
    context, strategy, shape = selections[0]
    if context.training is None or not context.training.edges or context.output != "full":
        raise RuntimeError("a training subject must request attention saves and output projection")
    phase = subject.name.removeprefix("layer_training_").removesuffix("_stateless")
    retained = phase == "backward"
    if not retained:
        launch = replace(launch, call=_consistent(launch.call, selections[0]))
    layer, cell = fx["training_layer"], fx["cell"]
    plan = _plan(context, strategy, shape)
    forward, read, write = training_bytes(context, strategy.forward, shape)
    return launch, {
        **plan,
        "working_memory_model": "training-peak/v1", "estimated_forward_bytes": forward,
        "estimated_read_first_bytes": read, "estimated_write_first_bytes": write,
        "forward_order": type(strategy.forward).__name__, "scan_order": type(strategy.backward).__name__,
        "workload": "training", "scope": subject.level, "phase": phase, "training_saves": True,
        "retained_graph": retained, "optimizer": False, "gradient_accumulation": False,
        "edges": context.training.edges, "output_projection": True, "input_projection": True,
        "setup": "retained eager forward" if retained else "untimed eager admission",
        "cotangents": None if phase == "forward" else "synthetic",
        "gradient_targets": ["hidden_states", *(k for k, p in layer.named_parameters() if p.requires_grad)],
        "inventory": inventory(inputs=launch.inputs, parameters=tuple(layer.parameters()), outputs=launch.outputs),
        "oracle": oracle_requirement(subject, cell), "cell_fields": asdict(cell), "draw_protocol": PROTOCOL,
        "decode": False, "causal": True, "batch": cell.B, "tokens": cell.tokens, "hidden": cell.hidden_size,
        "heads": cell.H, "terms": cell.group, "dtype": cell.dtype, "bias": layer.routing.bias, "seed": cell.seed,
        "gain": cell.gain, "padded_widths": list(context.widths), "op_d_v": context.value_width,
    }
