# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""FSLA — Factored Sparse Linear Attention.

FSLA is linear attention under a structured feature map. A head's recurrent state is
expanded into many sub-states that share the head's projections, and a learned routing
decides which sub-states each token reads and writes. That reduction IS this API: a
user who knows linear attention meets exactly ONE new concept here, the feature map,
and everything else is linear attention's own contract.

    y, state = fsla.prefill(routes, values, masks, density, state=state)

``routes`` is the ``(q, k)`` pair after the map -- a ``RouteFactors`` bundle, a scaled block a level-side, its rows plane-major
-- ``values`` is the value stream RAW, ``v_proj``'s bf16 ``[B, T, H_w, d_v]`` output as it is -- ``masks`` gives hints beside
the rows (a bit per (head, level), digit and token; a bit of 0 is the caller's guarantee that the row is zero; a (head,
level)'s mask may be absent, ``None``, which means dense), ``density`` is the live fraction per writer (a uint8
``[B, H_w, 1 + G, D]``, rounded to 256ths, built by ``fsla.masks_and_density`` or
``fsla.density_of_masks``; it chooses how the work is
laid out and changes no result), the ``state`` is its own argument, in and out. The call
carries only its inputs: it builds its own descriptor and workspace inside. The one-token decode step is
``fsla.decode_step(routes, values, state)``. The layer DECLARES its routing -- the topology once, a flat
nonnegative activation a write level, and the read terms' tuples -- and computes the bundles itself, in one producer call; a
caller of the op with its own levels builds the bundles with the same format utilities, ``RouteFactors.from_levels`` and
``ScaledBlock.quantize``, and hands its bf16 values as they are:

    routing = Routing(widths=(64, 64), write=RoutingTerm((entmax(1.5), softmax())),
                      read=(RoutingTerm((softmax(), entmax(1.5))),))
    layer = FSLA(routing, hidden_size=1024, num_heads=8, d_v=64).eval()

**No public name says `v3`.** This repository IS that generation; encoding it in the
API would force a break at the next one for a reason that is not an API reason.

**What is deliberately NOT here.** Plans, schedules, launch geometry, numeric arms,
allocator caps -- every one of them is how the op RUNS rather than what the model IS,
and the op decides how it runs, inside the call.

During 0.x, patches preserve the public API. Minor releases may change it with explicit migration guidance.
From 1.0 onward, breaking public API changes require a major version.

| Group | Names | Stability |
|---|---|---|
| op | `prefill`, `decode_step` | STABLE |
| feature map | `RouteFactors`, `Masks`, `masks_and_density`, `density_of_masks`, `Routing` | STABLE |
| scaled blocks | `ScaledBlock` (a routing level-side's rows) | STABLE |
| layer | `FSLA`, `LayerContinuation` | STABLE |
| state | `dense_state(...)`, `FSLAState` | STABLE |
| execution | `ExecutionContext`, `ExecutionStrategy`, `ForwardStrategy`, `TraversalOrder`, `ScanOrder`, `TrainingStrategy`,
`HeadFirst`, `TokenFirst`, `ReadFirst`, `WriteFirst`, `default_execution`,
`InfeasibleStrategy`, `working_memory_bytes(context, strategy)`, `heads_for_full_grid`, `minimum_efficient_tokens`,
`largest_fitting_tokens`, `maximize_tokens_within_budget`, `minimize_working_memory` | STABLE |
| configuration | `Topology`, `RoutingTerm`, `softmax()`, `entmax(alpha)`, `tied()` | STABLE |
| oracle | `naive_fsla` | STABLE signature, EXACT semantics — it is the definition |
"""

__version__ = "0.3.1"

from typing import TYPE_CHECKING

#: EACH PUBLIC NAME IS LOADED WHEN FIRST ASKED FOR (PEP 562), by the module that defines it: importing any `fsla` module runs
#: this file, so an eager list of every name made every module a dependency of every other, and a build target could not name
#: what a file really imports (docs/guides/build-graph.md#python). `from fsla import prefill` and `fsla.prefill` work as
#: before; `__all__` and the type checkers' view are the eager imports under `TYPE_CHECKING`.
#: `fsla.dense_state` is the CONSTRUCTOR and nothing else. The interface and the function live in the private `fsla._state`
#: (docs/specs/state/format.md)
_EXPORTS = {
    "FSLAState": "fsla._state",
    "dense_state": "fsla._state",
    "decode_step": "fsla.ops.decode",
    "prefill": "fsla.ops.prefill",
    "FSLA": "fsla.layer",
    "LayerContinuation": "fsla.layer",
    "naive_fsla": "fsla.oracle.naive",
    "RouteFactors": "fsla.operands.factors",
    "Masks": "fsla.operands.masks",
    "density_of_masks": "fsla.operands.masks",
    "masks_and_density": "fsla.operands.masks",
    "Routing": "fsla.routing.producer",
    "RoutingTerm": "fsla.routing.producer",
    "ScaledBlock": "fsla.operands.quant",
    "EntmaxActivation": "fsla.routing.types",
    "SoftmaxActivation": "fsla.routing.types",
    "Topology": "fsla.topology",
    "entmax": "fsla.routing.types",
    "softmax": "fsla.routing.types",
    "tied": "fsla.routing.types",
    "ExecutionContext": "fsla.execution.context",
    "ExecutionStrategy": "fsla.execution.strategies",
    "TraversalOrder": "fsla.execution.strategies",
    "ScanOrder": "fsla.execution.strategies",
    "ForwardStrategy": "fsla.execution.strategies",
    "ReadFirst": "fsla.execution.strategies",
    "TrainingStrategy": "fsla.execution.strategies",
    "WriteFirst": "fsla.execution.strategies",
    "working_memory_bytes": "fsla.execution.memory",
    "HeadFirst": "fsla.execution.strategies",
    "TokenFirst": "fsla.execution.strategies",
    "InfeasibleStrategy": "fsla.execution.strategies",
    "heads_for_full_grid": "fsla.execution.memory",
    "minimum_efficient_tokens": "fsla.execution.memory",
    "largest_fitting_tokens": "fsla.execution.memory",
    "default_execution": "fsla.execution.selectors",
    "maximize_tokens_within_budget": "fsla.execution.selectors",
    "minimize_working_memory": "fsla.execution.selectors",
}

if TYPE_CHECKING:
    from fsla._state import FSLAState, dense_state
    from fsla.execution.context import ExecutionContext
    from fsla.execution.memory import (
        heads_for_full_grid,
        largest_fitting_tokens,
        minimum_efficient_tokens,
        working_memory_bytes,
    )
    from fsla.execution.selectors import default_execution, maximize_tokens_within_budget, minimize_working_memory
    from fsla.execution.strategies import (
        ExecutionStrategy,
        ForwardStrategy,
        HeadFirst,
        InfeasibleStrategy,
        ReadFirst,
        ScanOrder,
        TokenFirst,
        TrainingStrategy,
        TraversalOrder,
        WriteFirst,
    )
    from fsla.layer import FSLA, LayerContinuation
    from fsla.operands.factors import RouteFactors
    from fsla.operands.masks import Masks, density_of_masks, masks_and_density
    from fsla.operands.quant import ScaledBlock
    from fsla.ops.decode import decode_step
    from fsla.ops.prefill import prefill
    from fsla.oracle.naive import naive_fsla
    from fsla.routing.producer import Routing, RoutingTerm
    from fsla.routing.types import EntmaxActivation, SoftmaxActivation, entmax, softmax, tied
    from fsla.topology import Topology


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'fsla' has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted([*globals(), *_EXPORTS])


__all__ = [
    # the ops — the prefill, the single autograd boundary (fsla/ops/prefill.py), and the decode step
    # (fsla/ops/decode.py)
    "prefill",
    "decode_step",
    # the feature map: the bundle (the whole producer contract) and the shipped producer
    "RouteFactors",
    "Masks",
    "masks_and_density",
    "density_of_masks",
    "Routing",
    "RoutingTerm",
    # the scaled block: a routing level-side's rows and the values (fsla/operands/quant.py)
    "ScaledBlock",
    # layer
    "FSLA",
    "LayerContinuation",
    # the stateful surface — a fixed-size recurrent state, NOT a KV cache
    "dense_state",
    "FSLAState",
    # Prefill execution
    "ExecutionContext",
    "ExecutionStrategy",
    "ScanOrder",
    "ForwardStrategy",
    "ReadFirst",
    "TrainingStrategy",
    "TraversalOrder",
    "WriteFirst",
    "working_memory_bytes",
    "HeadFirst",
    "TokenFirst",
    "InfeasibleStrategy",
    "default_execution",
    "heads_for_full_grid",
    "minimum_efficient_tokens",
    "largest_fitting_tokens",
    "maximize_tokens_within_budget",
    "minimize_working_memory",
    # oracle — ships in the wheel; it is the definition (docs/guides/testing.md)
    "naive_fsla",
    # configuration
    "Topology",
    "SoftmaxActivation",
    "EntmaxActivation",
    # tagged activation constructors and the tied marker — users write these, never property metadata
    "softmax",
    "entmax",
    "tied",
    "__version__",
]
