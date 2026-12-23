# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""A parameter's copy in the dtype a step with no gradient reads, made once and reused while the parameter
is unchanged (docs/specs/interface/routing.md, projection-weight).

Casting a weight on every call is a whole pass over it, and at one token a step that pass costs more than the work
it feeds: the routing projection's cast of `route_W` measured ~55 us a decode step at `H = 16`, the value and output
projections' casts ~12 us more. The copy is keyed on the parameter's version counter, storage, device and the dtype
asked for, so an in-place update (an optimizer step, `load_state_dict`) or a move rebuilds it. A step a gradient flows
through never reads it: its cast is part of the graph.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class _Entry:
    key: tuple
    value: torch.Tensor
    stream: torch.cuda.Stream | None
    ready: torch.cuda.Event | None


class InferenceCopy:
    """One parameter's no-grad copy: ``copy(W, dtype)`` is ``W.to(dtype)``, or ``form(W.to(dtype))`` for an instance made
    with a ``form`` (the layer's value rows padded to the op's width), rebuilt only when ``W`` moved."""

    def __init__(self, form=None) -> None:
        self._form = form
        self._entry: _Entry | None = None

    def __getstate__(self):
        # Device events and cached storage belong to this instance alone.
        return {"_form": self._form, "_entry": None}

    def __call__(self, W: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        key = (W._version, W.data_ptr(), W.device, dtype)
        stream = torch.cuda.current_stream(W.device) if W.is_cuda else None
        entry = self._entry
        if entry is None or entry.key != key:
            if stream is not None:
                W.record_stream(stream)
            cast = W.detach().to(dtype)
            value = cast if self._form is None else self._form(cast)
            # A cold capture owns its intermediates. Never publish them to eager callers.
            if stream is not None and torch.cuda.is_current_stream_capturing():
                return value
            ready = stream.record_event() if stream is not None else None
            self._entry = _Entry(key, value, stream, ready)
            return value
        if stream is not None and stream != entry.stream:
            stream.wait_event(entry.ready)
            entry.value.record_stream(stream)
        return entry.value


def reads_copy(W: torch.Tensor) -> bool:
    """A step reads the copy exactly when no gradient can flow to ``W``."""
    return not (torch.is_grad_enabled() and W.requires_grad)
