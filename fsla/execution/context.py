# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Metadata for a single prefill invocation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from fsla._state import format_of
from fsla.execution.strategies import InfeasibleStrategy
from fsla.ops.produce import HIDDEN_ALIGNMENT
from fsla.routing.projection import RouterLayout


@dataclass(frozen=True, slots=True)
class TrainingStorage:
    """Whole-call storage outside the block schedule. FP32 results reuse their accumulator."""
    layout: RouterLayout
    edges: int
    parameter_accumulation: int
    parameter_casts: int
    output_weight: int


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    """Immutable prefill facts. Widths are aligned in `widths` and unpadded in `logical_widths`.

    `value_width` is the op's channel count, between the layer's logical count and the state's stored width.
    `output` is `full` or `projected`. No field retains an operand or requires a tensor value.
    """

    widths: tuple[int, ...]
    masked: tuple[int, int]
    batch: int
    write_heads: int
    read_terms: int
    value_width: int
    device: torch.device
    length: int
    logical_widths: tuple[int, ...]
    hidden_width: int
    logical_value_width: int
    stored_value_width: int
    state_bytes_per_head: int
    stateful: bool
    output: Literal["full", "projected"]
    input_strides: tuple[int, int, int]
    input_base_mod_16: int
    capability: tuple[int, int]
    multiprocessors: int
    window: int
    gain_columns: int
    producer_rows: int
    aliased_mask_digits: int
    training: TrainingStorage | None = None

    def __post_init__(self):
        if min(self.length, self.batch, self.write_heads) < 1:
            raise InfeasibleStrategy("prefill requires positive length, batch and write heads")


def context_of(layer, x: torch.Tensor, *, stateful: bool, output: str) -> ExecutionContext:
    """Read only declaration, tensor metadata and device properties."""
    from fsla.ops._ext import device_index
    from fsla.ops.window import _window_of

    topology = layer.routing.topology
    widths = topology.padded_widths
    layout = layer.routing.layout()
    masked = tuple(sum(1 << level for level in range(topology.D) if layout.can_zero(side, level))
                   for side in ("read", "write"))
    fmt = format_of(layer.routing.topology, batch_heads=1, d_v=layer.op_d_v)
    props = torch.cuda.get_device_properties(x.device) if x.is_cuda else None
    shared = sum(width for i, width in enumerate(widths)
                 if masked[0] & (1 << i) and not layout.has_read_mask_storage(i))
    rows = (1 + layer.read_terms) * len(widths) - sum(
        len(layout.tied_terms(i)) for i in range(len(widths)))
    return ExecutionContext(
        widths=widths, masked=masked, batch=x.shape[0], write_heads=layer.num_heads,
        read_terms=layer.read_terms, value_width=layer.op_d_v, device=x.device, length=x.shape[1],
        logical_widths=tuple(layer.routing.topology.widths), hidden_width=layer.hidden_size,
        logical_value_width=layer.d_v, stored_value_width=fmt.DV, state_bytes_per_head=fmt.atoms_per_bh * fmt.page_bytes,
        input_strides=tuple(x.stride()), input_base_mod_16=x.data_ptr() % HIDDEN_ALIGNMENT,
        stateful=stateful, output=output,
        capability=(props.major, props.minor) if props else (0, 0),
        multiprocessors=props.multi_processor_count if props else 0,
        window=_window_of(device_index(x.device)) if x.is_cuda else 0,
        gain_columns=layout.gain_columns, producer_rows=rows, aliased_mask_digits=shared * layer.read_terms)
