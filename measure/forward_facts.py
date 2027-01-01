# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Untimed evidence for the FSLA forward timing entries. A test label names required evidence only.

The entry's cell keeps its original dimensions under cell_fields. The outer workload describes the call actually
made, including the one token following a layer cell's prefill. Support counts exclude token padding.
Writer density uses physical tiles.
"""
from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict

import torch
from fsla_devtools.cells.streams import PROTOCOL as DRAW_PROTOCOL
from fsla_devtools.timing.memory import inventory

from fsla._state import stored_width
from fsla.execution.geometry import HeadBlock
from fsla.execution.prefill import _observe_execution, block_weights
from fsla.ops.prefill import op_value_width
from fsla.state_format import page_layout
from fsla.topology import Topology

#: Required tests by subject. A setup run cannot certify a passing result for the current revision and dispatch.
_FORWARD = "//measure/tests:test_forward_oracle_device"
ORACLES = {
    "kernel_produce_prefill": "//csrc/fsla/src/produce_prefill:oracle.results",
    "kernel_produce_decode": "//csrc/fsla/src/produce_decode:oracle.results",
    "kernel_readout_backward": "//csrc/fsla/src/readout_backward:oracle.results",
    "kernel_carry_backward_plan": "//csrc/fsla/src/carry_backward_plan:oracle.results",
    "kernel_carry_backward_plan_write": "//csrc/fsla/src/carry_backward_plan:oracle_write.results",
    "kernel_carry_backward_read": "//csrc/fsla/src/carry_backward_read:oracle.results",
    "kernel_carry_backward_write": "//csrc/fsla/src/carry_backward_write:oracle.results",
    "kernel_intra_backward": "//csrc/fsla/src/intra_backward:oracle.results",
    "kernel_produce_prefill_backward": "//csrc/fsla/src/produce_prefill_backward:oracle.results",
    "kernel_carry_plan": "//csrc/fsla/src/carry_plan/tests:test_carry_plan_oracle",
    "kernel_carry": "//csrc/fsla/src/carry:oracle.results",
    "kernel_intra": "//csrc/fsla/src/intra:oracle.results",
    "kernel_readout": "//csrc/fsla/src/readout:oracle.results",
    "op_prefill_synthetic_stateless": "//tests/oracle:forward.results",
    "op_prefill_synthetic_retaining": "//tests/oracle:forward.results",
    "kernel_decode": "//csrc/fsla/src/decode:oracle.results",
    "op_decode_synthetic": "//csrc/fsla/src/decode:oracle.results",
    "op_prefill_stateless": _FORWARD,
    "op_prefill_retaining": _FORWARD,
    "op_prefill_continued": _FORWARD,
    "op_decode_empty": _FORWARD,
    "op_decode_populated": _FORWARD,
    "projected_prefill_stateless": _FORWARD,
    "projected_prefill_retaining": _FORWARD,
    "projected_prefill_continued": _FORWARD,
    "projected_decode_empty": _FORWARD,
    "projected_decode_populated": _FORWARD,
    "layer_prefill_stateless": _FORWARD,
    "layer_training_forward_stateless": "//tests/oracle:oracle_training.results",
    "layer_training_backward_stateless": "//tests/oracle:oracle_training.results",
    "layer_training_step_stateless": "//tests/oracle:oracle_training.results",
    "layer_prefill_retaining": _FORWARD,
    "layer_prefill_continued": _FORWARD,
    "layer_decode_empty": _FORWARD,
    "layer_decode_populated": _FORWARD,
}


def oracle_requirement(subject, cell) -> dict:
    """A missing mapping stays visible. Even a mapped entry needs a passing, separately stored validation record."""
    target = ORACLES.get(subject.name)
    return {"target": target, "subject": subject.name, "cell": cell.name, "scope": subject.level,
            "status": "unverified" if target else "unmapped"}


def _stats(counts: Counter) -> dict:
    """Token and batch pooled nearest-rank quantiles, including dead rows."""
    total = sum(counts.values())
    result = {"samples": total, "mean": sum(k * v for k, v in counts.items()) / total}
    cumulative = 0
    for value in sorted(counts):
        cumulative += counts[value]
        for quantile in (50, 90, 99):
            if 100 * cumulative >= quantile * total:
                result.setdefault(f"p{quantile}", value)
    return result


class Support:
    """Merge integer histograms across segments per head and read term. Products are per term, never a union."""

    def __init__(self) -> None:
        self.counts = defaultdict(Counter)
        self.density = []

    def writers(self, density, start=0, batch=0, head=0):
        """Keep each physical [sequence, writer, side, level] matrix with its logical origins."""
        self.density.append({"token": start, "batch": batch, "head": head, "bytes": density.tolist()})

    def add(self, routes, length: int, first_head: int) -> None:
        for side, terms in (("write", 1), ("read", routes.read_terms)):
            counts = [routes.rows(d, side)[:, :length].count_nonzero(dim=-1) for d in range(routes.topology.D)]
            levels = torch.stack(counts)
            levels = torch.cat((levels, levels.prod(dim=0, keepdim=True))).cpu()
            for level, plane in enumerate(levels):
                for index, rows in enumerate(plane.flatten(0, 1).T):
                    head, term = divmod(index, terms)
                    key = (side, first_head + head, term, level)
                    values, freq = rows.unique(return_counts=True)
                    self.counts[key].update(dict(zip(values.tolist(), freq.tolist(), strict=True)))

    def report(self, depth: int) -> list[dict]:
        return [{"side": side, "head": head, "term": term if side == "read" else None,
                 "level": level if level < depth else "product", **_stats(hist)}
                for (side, head, term, level), hist in sorted(self.counts.items())]


def _layer_support(layer, x, shape, decode: bool) -> Support:
    """Regenerate one block and segment at a time from the timed input and weights outside capture."""
    from fsla.ops.produce import produce_decode, produce_prefill

    support = Support()
    weights = layer._weights(x)
    if decode:
        routes, _ = produce_decode(x, layer.routing, weights)
        support.add(routes, 1, 0)
    else:
        for block in shape.blocks(x.shape[0], layer.num_heads):
            selected = block_weights(weights, block, layer.op_d_v)
            for start, end in shape.bounds(x.shape[1]):
                part = x[slice(*block.batch), start:end]
                bundle = produce_prefill(part, layer.routing, selected, whole_tiles=True)
                routes, density = bundle[0], bundle[3]
                del bundle
                support.writers(density, start, block.batch[0], block.heads[0])
                support.add(routes, end - start, block.heads[0])
                del routes, density
    return support


def _plan(context, strategy, shape) -> dict:
    from fsla.execution.memory import working_memory_bytes

    return _ranges(shape.bounds(context.length), shape.blocks(context.batch, context.write_heads),
                   type(strategy).__name__,
                   {key: value.__name__ if isinstance(value, type) else value
                    for key, value in dataclasses.asdict(strategy).items()}, working_memory_bytes(context, strategy))


def _ranges(bounds, blocks, strategy=None, limits=None, working_bytes=None) -> dict:
    return {"strategy": strategy, "strategy_limits": limits, "working_memory_bytes": working_bytes,
            "working_memory_model": "call-peak/v1" if working_bytes is not None else None,
            "segments": [end - start for start, end in bounds], "segment_count": len(bounds),
            "segment_bounds": bounds, "head_blocks": [dataclasses.asdict(block) for block in blocks],
            "split_owner": "layer" if len(bounds) > 1 or len(blocks) > 1 else "none"}


def _sequence(name: str, boundary: str, decode: bool) -> list[str]:
    if name in ("kernel_carry_backward_read", "kernel_carry_backward_write"):
        return ["carry_backward_plan", name.removeprefix("kernel_")]
    if name == "kernel_carry_backward_plan_write":
        return ["carry_backward_plan"]
    if boundary == "kernel":
        return [name.removeprefix("kernel_")]
    steps = ["decode"] if decode else ["scale_products", "carry_plan", "carry", "intra", "readout"]
    if boundary in ("projected", "layer"):
        steps.insert(0, "produce_decode" if decode else "produce_prefill")
    if boundary == "layer":
        steps.append("output_projection")
    return steps


def _consistent(call, expected):
    """A selector that changes its choice at warmup or graph capture invalidates the measured configuration."""
    def run():
        with _observe_execution() as observed:
            output = call()
        if observed != [expected]:
            raise ValueError("prefill execution changed since the benchmark recorded its plan")
        return output

    return run


def prepare(subject, fx: dict) -> tuple:
    """Record the setup prefix separately from the measured boundary. Neither needs a second selection."""
    with _observe_execution() as prefixes:
        launch = subject.build(fx)
    if subject.name.startswith("layer_training_"):
        from measure.training import describe

        return describe(subject, fx, launch, prefixes)
    return _describe(subject, fx, launch, prefixes)


@torch.no_grad()
def _describe(subject, fx: dict, launch, prefixes) -> tuple:
    """Validate the measured boundary once and restore its entry bytes before the stopwatch takes ownership."""
    spec, name, boundary = fx["cell"], subject.name, subject.level
    layer = fx["layer"] if spec.kind == "layer" else None
    decode = subject.decodes or spec.kind == "decode" or name == "kernel_produce_decode"
    context = spec.tokens if name.endswith("_populated") else spec.context
    tokens = 1 if decode else spec.tokens
    retained = launch.state_bytes is not None
    source = "none"
    if retained:
        source = "production" if context else ("synthetic" if spec.state == "carried" else "empty")
    projected = boundary in ("projected", "layer")
    full = boundary == "layer"
    backend = "decode" if decode else "prefill"
    width = op_value_width(spec.dv) if layer is not None else spec.dv
    observed = []
    if boundary in ("projected", "layer", "op"):
        try:
            with _observe_execution() as observed:
                output = launch.call()
            if name == "op_prefill_synthetic_stateless":
                output = output[0]
            expected = (spec.B, tokens, spec.hidden_size) if full else (spec.B, tokens, spec.H, width)
            if tuple(output.shape) != expected:
                raise ValueError(f"{name} returned {tuple(output.shape)}, expected {expected}")
            del output
        finally:
            if launch.reset is not None:
                launch.reset()

    # Each layer prefill selects one execution plan. A decode bypasses the selector, even after a prefix.
    if len(prefixes) != int(context > 0) or len(observed) != int(projected and not decode):
        raise ValueError(f"{name} recorded {len(prefixes)} prefixes and {len(observed)} timed prefills")
    prefix = _plan(*prefixes[0]) if prefixes else None
    if observed:
        call, strategy, shape = observed[0]
        if call.output != ("full" if full else boundary) or call.stateful != retained or call.length != tokens:
            raise ValueError(f"{name} prefill context disagrees with requested boundary")
        launch = dataclasses.replace(launch, call=_consistent(launch.call, observed[0]))
        plan = _plan(call, strategy, shape)
    else:
        shape = None
        plan = _ranges([(0, tokens)], [HeadBlock((0, spec.B), (0, spec.H))])
    support = None
    if projected:
        support = _layer_support(layer, launch.inputs[0], shape, decode)
    elif boundary == "op" or name == "kernel_decode":
        support = Support()
        support.add(launch.inputs[0], tokens, 0)
        if not decode:
            support.writers(launch.inputs[3])
    elif name in ("kernel_produce_prefill", "kernel_produce_decode"):
        result = launch.call()
        support = Support()
        support.add(result.routes if decode else result[0], tokens, 0)
        if not decode:
            support.writers(result[3])
        del result

    densities = support.density if support is not None else []
    if launch.density is not None:
        densities.append({"token": 0, "batch": 0, "head": 0, "bytes": launch.density.tolist()})
    holds_layer = projected or name in ("kernel_produce_prefill", "kernel_produce_decode")
    # Store byte counts alone. Holding the setup tensors would change what the worker measures.
    layout = inventory(state=launch.plane, inputs=launch.inputs,
                       parameters=tuple(layer.parameters()) if holds_layer else (),
                       outputs=launch.outputs, workspace=launch.scratch, benchmark_only=launch.snapshot)
    memory = layout["physical_bytes"]
    padded = Topology(spec.routing.topology).padded_widths
    #: Useful state bytes at logical widths, with one s24 mantissa per value, a float mass and the
    #: exponent bytes actually used by each leaf. All extra channels, leaves and unused tail bytes are padding.
    logical = 0
    if retained:
        groups = page_layout(stored_width(width)).groups
        logical = spec.B * spec.H * spec.routing.N * (3 * spec.dv + 4 + groups)
    workload = ("decode" if decode else "continued" if context else "retaining" if retained else "stateless")
    extra = {}
    if "backward" in name.split("_"):
        workload = "backward"
        planner = name.startswith("kernel_carry_backward_plan")
        extra = {"training_saves": True, "setup": "untimed prefill producer",
                 "cotangents": None if planner else "synthetic"}
        if name.startswith("kernel_carry_backward_"):
            extra.update(planning="isolated" if planner else "included",
                         consumer="write" if name.endswith("_write") else "read")
    return launch, {
        **extra,
        "workload": workload, "decode": decode, "bias": layer.routing.bias if layer is not None else None,
        "scope": boundary, "context": context, "tokens": tokens, "total_tokens": context + tokens, "batch": spec.B,
        "dtype": spec.dtype, "hidden": spec.hidden_size if layer is not None else None, "heads": spec.H, "d_v": spec.dv,
        "draw_protocol": DRAW_PROTOCOL if spec.kind == "layer" else None,
        "slots": spec.routing.N, "terms": spec.group, "gain": spec.gain, "seed": spec.seed, "causal": True,
        "routing": dataclasses.asdict(spec.routing), "cell_fields": dataclasses.asdict(spec),
        "op_d_v": width, "stored_d_v": stored_width(width), "padded_widths": list(padded),
        "backend": backend if boundary in ("op", "layer", "projected") else name,
        "output_projection": full, "input_projection": holds_layer, "prefix_source": source,
        "retained": retained, "state_bytes": memory["state"], "inventory": layout,
        "logical_state_bytes": logical, "state_padding_bytes": memory["state"] - logical,
        "prefix_plan": prefix, **plan,
        "writer_density": densities,
        "support": None if support is None else support.report(spec.routing.D),
        "stages": _sequence(name, boundary, decode), "oracle": oracle_requirement(subject, spec),
    }
