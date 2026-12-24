# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Untimed evidence for the FSLA forward timing entries. A test label names required evidence only.

The entry's cell keeps its original dimensions under cell_fields. The outer workload describes the call actually
made, including the one token following a layer cell's prefill. All shapes and support counts exclude padded tokens.
"""
from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict

import torch

from fsla._state import stored_width
from fsla.execution.prefill import block_weights
from fsla.execution.strategies import HeadBlock, _observe_execution
from fsla.ops.prefill import op_value_width
from fsla.routing.types import Topology
from fsla.state_format import page_layout

#: Required tests by subject. A setup run cannot certify a passing result for the current revision and dispatch.
_FORWARD = "//measure/tests:test_forward_oracle_device"
ORACLES = {
    "produce": "//csrc/fsla/src/produce:oracle.results",
    "produce_decode": "//csrc/fsla/src/produce:oracle.results",
    "carry_plan": "//csrc/fsla/src/carry_plan/tests:test_carry_plan_oracle",
    "carry": "//csrc/fsla/src/carry:oracle.results",
    "carry_op": "//csrc/fsla/src/carry:oracle.results",
    "carry_fold": "//csrc/fsla/src/carry:fold_oracle.results",
    "carry_fold_op": "//csrc/fsla/src/carry:fold_oracle.results",
    "intra": "//csrc/fsla/src/intra:oracle.results",
    "readout": "//csrc/fsla/src/readout:oracle.results",
    "prefill": "//tests/oracle:forward.results",
    "prefill_stateful": "//tests/oracle:forward.results",
    "decode_step": "//csrc/fsla/src/decode:oracle.results",
    "decode_public": "//csrc/fsla/src/decode:oracle.results",
    "layer_op": _FORWARD,
    "layer_op_stateful": _FORWARD,
    "layer_op_continued": _FORWARD,
    "decode_public_populated": _FORWARD,
    "layer_prefill": _FORWARD,
    "layer_prefill_stateful": _FORWARD,
    "layer_prefill_continued": _FORWARD,
    "layer_decode": _FORWARD,
    "layer_decode_populated": _FORWARD,
    "forward_prefill": _FORWARD,
    "forward_prefill_stateful": _FORWARD,
    "forward_prefill_continued": _FORWARD,
    "forward_decode_empty": _FORWARD,
    "forward_decode_populated": _FORWARD,
}


def oracle_requirement(subject, cell) -> dict:
    """A missing mapping stays visible. Even a mapped entry needs a passing, separately stored validation record."""
    target = ORACLES.get(subject.name)
    return {"target": target, "subject": subject.name, "cell": cell.name, "scope": scope(subject),
            "status": "unverified" if target else "unmapped"}


def scope(subject) -> str:
    if subject.name in ("decode_step", "carry_op", "carry_fold_op"):
        return "prepared"
    if subject.level == "layer":
        return "full" if subject.name.startswith("forward_") else "projected"
    return subject.level


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for v in value:
            yield from _tensors(v)
    elif value is not None:
        if hasattr(value, "tensors"):
            yield from value.tensors()
        else:
            for field in dataclasses.fields(value):
                yield from _tensors(getattr(value, field.name))


def storage(**categories) -> dict:
    """Physical bytes. Attribute shared backing to the first category that holds it, including compact-looking views."""
    seen = set()
    sizes = {}
    for key, values in categories.items():
        sizes[key] = 0
        for value in _tensors(values):
            backing = value.untyped_storage()
            identity = (backing.device, backing.data_ptr())
            if identity not in seen:
                seen.add(identity)
                sizes[key] += backing.nbytes()
    return sizes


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
    from fsla.ops.produce import produce_decode

    support = Support()
    weights = layer._weights(x)
    if decode:
        routes, _ = produce_decode(x, layer.routing, weights)
        support.add(routes, 1, 0)
    else:
        for block in shape.blocks(x.shape[0], layer.num_heads):
            selected = block_weights(weights, block, layer.op_d_v)
            for start, end in shape.bounds(x.shape[1]):
                routes = layer._produce(x[slice(*block.batch), start:end], selected, whole_tiles=True)[0]
                support.add(routes, end - start, block.heads[0])
                del routes
    return support


def _plan(context, strategy, shape) -> dict:
    from fsla.execution.memory import _peak

    return _ranges(shape.bounds(context.length), shape.blocks(context.batch, context.write_heads),
                   type(strategy).__name__, dataclasses.asdict(strategy), _peak(context, strategy, shape)[0])


def _ranges(bounds, blocks, strategy=None, limits=None, working_bytes=None) -> dict:
    return {"strategy": strategy, "strategy_limits": limits, "working_memory_bytes": working_bytes,
            "segments": [end - start for start, end in bounds], "segment_count": len(bounds),
            "segment_bounds": bounds, "head_blocks": [dataclasses.asdict(block) for block in blocks],
            "split_owner": "layer" if len(bounds) > 1 or len(blocks) > 1 else "none"}


def _sequence(name: str, boundary: str, decode: bool) -> list[str]:
    if boundary == "kernel":
        return [name]
    if name in ("carry_op", "carry_fold_op"):
        return ["scale_products", "carry_plan", name.removesuffix("_op")]
    steps = ["decode"] if decode else ["scale_products", "carry_plan", "carry", "intra", "readout"]
    if boundary in ("projected", "full"):
        steps.insert(0, "produce_decode" if decode else "produce")
    if boundary == "full":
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
    return _describe(subject, fx, launch, prefixes)


@torch.no_grad()
def _describe(subject, fx: dict, launch, prefixes) -> tuple:
    """Validate the measured boundary once and restore its entry bytes before the stopwatch takes ownership."""
    spec, name, boundary = fx["cell"], subject.name, scope(subject)
    layer = fx["layer"] if spec.kind == "layer" else None
    decode = subject.decodes or spec.kind == "decode" or name == "produce_decode"
    context = spec.tokens if name.endswith("_populated") else spec.context
    tokens = 1 if decode else spec.tokens
    retained = launch.state_bytes is not None
    source = "none"
    if retained:
        source = "production" if context else ("synthetic" if spec.state == "carried" else "empty")
    projected = boundary in ("projected", "full")
    full = boundary == "full"
    backend = "decode" if decode else "prefill"
    width = op_value_width(spec.dv) if layer is not None else spec.dv
    observed = []
    if boundary in ("projected", "full", "op"):
        try:
            with _observe_execution() as observed:
                output = launch.call()
            if name == "prefill":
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
        if call.output != boundary or call.stateful != retained or call.length != tokens:
            raise ValueError(f"{name} prefill context disagrees with requested boundary")
        launch = dataclasses.replace(launch, call=_consistent(launch.call, observed[0]))
        plan = _plan(call, strategy, shape)
    else:
        shape = None
        plan = _ranges([(0, tokens)], [HeadBlock((0, spec.B), (0, spec.H))])
    support = None
    if projected:
        support = _layer_support(layer, launch.inputs[0], shape, decode)
    elif boundary == "op" or name == "decode_step":
        support = Support()
        support.add(launch.inputs[0], tokens, 0)
    elif name in ("produce", "produce_decode"):
        result = launch.call()
        support = Support()
        support.add(result.routes if decode else result[0], tokens, 0)
        del result

    holds_layer = projected or name in ("produce", "produce_decode")
    memory = storage(state=launch.plane, snapshot=launch.snapshot, scratch=launch.scratch,
                     inputs=launch.inputs, parameters=tuple(layer.parameters()) if holds_layer else ())
    memory["outside_allocator"] = launch.outside_allocator() if launch.outside_allocator else 0
    padded = Topology.opaque(spec.routing.topology, spec.group).padded_widths
    #: Useful state bytes at logical widths, with one s24 mantissa per value, a float mass and the
    #: exponent bytes actually used by each leaf. All extra channels, leaves and unused tail bytes are padding.
    logical = 0
    if retained:
        groups = page_layout(stored_width(width)).groups
        logical = spec.B * spec.H * spec.routing.N * (3 * spec.dv + 4 + groups)
    workload = ("decode" if decode else "continued" if context else "retaining" if retained else "stateless")
    return launch, {
        "workload": workload, "decode": decode, "bias": layer.routing.bias if layer is not None else None,
        "scope": boundary, "context": context, "tokens": tokens, "total_tokens": context + tokens, "batch": spec.B,
        "dtype": spec.dtype, "hidden": spec.hidden_size if layer is not None else None, "heads": spec.H, "d_v": spec.dv,
        "slots": spec.routing.N, "terms": spec.group, "gain": spec.gain, "seed": spec.seed, "causal": True,
        "routing": dataclasses.asdict(spec.routing), "cell_fields": dataclasses.asdict(spec),
        "op_d_v": width, "stored_d_v": stored_width(width), "padded_widths": list(padded),
        "backend": backend if boundary in ("op", "full", "projected") else name,
        "output_projection": full, "input_projection": holds_layer, "prefix_source": source,
        "retained": retained, "state_bytes": memory["state"], "fixture_bytes": memory,
        "logical_state_bytes": logical, "state_padding_bytes": memory["state"] - logical,
        "peak_basis": "eager allocator including fixtures", "prefix_plan": prefix, **plan,
        "support": None if support is None else support.report(spec.routing.D),
        "stages": _sequence(name, boundary, decode), "oracle": oracle_requirement(subject, spec),
    }
