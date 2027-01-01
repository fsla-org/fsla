# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""End-to-end prefill training subjects through the public layer and first-order autograd."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from fsla_devtools.cells.streams import Stream

from measure.cells.layer import seeded_layer
from measure.subjects import Launch


@dataclass(frozen=True)
class TrainingCall:
    """The ordinary layer draw shared by timing and numerical comparison."""

    layer: torch.nn.Module
    x: torch.Tensor
    dy: torch.Tensor | None

    def targets(self) -> dict[str, torch.Tensor]:
        """Expose requested gradient edges in the order used by autograd and timing records."""
        return {"hidden_states": self.x, **_parameters(self.layer)}

    def forward(self) -> torch.Tensor:
        y, continuation = self.layer(self.x)
        if continuation.state is not None or y.shape != self.x.shape or y.grad_fn is None:
            raise RuntimeError("a training subject requires a stateless differentiable layer output")
        return y


def _parameters(layer):
    return {name: p for name, p in layer.named_parameters() if p.requires_grad and p.numel()}


def fixture(fx: dict, *, with_dy: bool = True) -> TrainingCall:
    """Use the logical hidden slice, a fresh trainable layer and a separate draw for every output token."""
    cell = fx["cell"]
    x = fx["x"][:, :cell.tokens].detach().clone(memory_format=torch.contiguous_format).requires_grad_()
    layer = fx["training_layer"] = seeded_layer(cell, x.device, bias=True).train()
    dy = None
    if with_dy:
        dy = torch.randn(x.shape, generator=Stream.QUERY.generator(cell.seed, x.device), device=x.device, dtype=x.dtype)
    return TrainingCall(layer, x, dy)


@torch.enable_grad()
def build(fx: dict, *, phase: str) -> Launch:
    """One untimed public forward verifies the training path and prepares the backward-only graph."""
    return phase_launch(fixture(fx, with_dy=phase != "forward"), phase)


@torch.enable_grad()
def phase_launch(call: TrainingCall, phase: str) -> Launch:
    """Run the same phase on the timed draw and on the compact oracle inputs."""
    initial = call.forward()
    if phase == "forward":
        return Launch(call=torch.enable_grad()(call.forward), inputs=(call.x,))

    targets = tuple(call.targets().values())

    @torch.enable_grad()
    def pullback(y, retain):
        return torch.autograd.grad(y, targets, grad_outputs=call.dy, retain_graph=retain)

    if phase == "backward":
        return Launch(call=lambda: pullback(initial, True), inputs=(call.x, call.dy), outputs=(initial,))
    if phase != "step":
        raise ValueError(f"unknown training phase {phase!r}")

    @torch.enable_grad()
    def step():
        y = call.forward()
        return y, *pullback(y, False)

    return Launch(call=step, inputs=(call.x, call.dy))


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
    forward, read, write = training_bytes(context, strategy, shape)
    return launch, {
        **plan,
        "working_memory_model": "training-peak/v3", "estimated_forward_bytes": forward,
        "workspace_budget_bytes": strategy.memory_budget_bytes or plan["working_memory_bytes"],
        "estimated_read_first_bytes": read, "estimated_write_first_bytes": write,
        "forward_order": strategy.forward.__name__, "backward_order": strategy.backward.__name__,
        "scan_order": strategy.scan.__name__,
        "workload": "training", "scope": subject.level, "phase": phase, "training_saves": True,
        "retained_graph": retained, "optimizer": False, "gradient_accumulation": False,
        "edges": context.training.edges, "output_projection": True, "input_projection": True,
        "setup": "retained eager forward" if retained else "untimed eager admission",
        "cotangents": None if phase == "forward" else "synthetic",
        "gradient_targets": ["hidden_states", *_parameters(layer)],
        "parameters": {name: dict(shape=list(t.shape), elements=t.numel(), dtype=str(t.dtype))
                       for name, t in _parameters(layer).items()},
        "streams": {s.name: s.seed(cell.seed) for s in (Stream.HIDDEN, Stream.ROUTER, Stream.VALUE_WEIGHT,
                                                      Stream.OUTPUT_WEIGHT, Stream.QUERY) if phase != "forward"
                    or s != Stream.QUERY},
        "dy_stream": None if phase == "forward" else Stream.QUERY.name,
        "dy_seed": None if phase == "forward" else Stream.QUERY.seed(cell.seed),
        "inventory": inventory(inputs=launch.inputs, parameters=tuple(layer.parameters()), outputs=launch.outputs),
        "oracle": oracle_requirement(subject, cell), "cell_fields": asdict(cell), "draw_protocol": PROTOCOL,
        "decode": False, "causal": True, "batch": cell.B, "tokens": cell.tokens, "hidden": cell.hidden_size,
        "heads": cell.H, "terms": cell.group, "dtype": cell.dtype, "bias": layer.routing.bias, "seed": cell.seed,
        "gain": cell.gain, "padded_widths": list(context.widths), "op_d_v": context.value_width,
    }
