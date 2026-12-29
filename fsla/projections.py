# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Native padded projections with logical checkpoint shapes."""
from __future__ import annotations

import torch
import torch.nn as nn


def assigned_weight(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Use suitable checkpoint storage directly. BF16 producer loads require 16-byte alignment."""
    weight = tensor.to(dtype)
    if not weight.is_contiguous() or (dtype == torch.bfloat16 and not weight.is_meta and weight.data_ptr() % 16):
        return weight.clone(memory_format=torch.contiguous_format)
    return weight


class Projection(nn.Linear):
    """A linear with one padded axis in storage and logical per-head widths in checkpoints."""

    def __init__(self, hidden: int, heads: int, width: int, stored: int, *, value: bool) -> None:
        self.heads, self.width, self.stored = heads, width, stored
        self.axis = 0 if value else 1
        self.logical_shape = (heads * width, hidden) if value else (hidden, heads * width)
        shape = (heads * stored, hidden) if value else (hidden, heads * stored)
        super().__init__(shape[1], shape[0], bias=False, dtype=torch.bfloat16)

    def _channels(self, weight: torch.Tensor, width: int) -> torch.Tensor:
        return weight.unflatten(self.axis, (self.heads, width)).narrow(self.axis + 1, 0, self.width)

    def _store(self, source: torch.Tensor, target: torch.Tensor) -> None:
        if self.width != self.stored:
            target.zero_()
        self._channels(target, self.stored).copy_(self._channels(source, self.width))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Draw exactly the logical Linear, including its fan-in and random-number consumption."""
        logical = self.weight.new_empty(self.logical_shape, dtype=torch.float32)
        nn.init.kaiming_uniform_(logical, a=5 ** 0.5)
        self._store(logical, self.weight)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self.width != self.stored:
            key = prefix + "weight"
            logical = self._channels(destination[key], self.stored)
            destination[key] = logical.clone(memory_format=torch.contiguous_format).view(self.logical_shape)

    @torch.no_grad()
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        key = prefix + "weight"
        source = state_dict.get(key)
        if isinstance(source, torch.Tensor):
            if tuple(source.shape) != self.logical_shape:
                error_msgs.append(f"size mismatch for {key}: expected {self.logical_shape}, got {tuple(source.shape)}")
                return
            if self.width != self.stored:
                packed = source.new_empty(self.weight.shape, dtype=self.weight.dtype)
                self._store(source, packed)
                state_dict[key] = packed
            elif local_metadata.get("assign_to_params_buffers"):
                state_dict[key] = (assigned_weight(source, self.weight.dtype) if self.axis == 0
                                   else source.to(self.weight.dtype).contiguous())
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def project(self, vectors: torch.Tensor, destination: torch.Tensor | None = None) -> torch.Tensor:
        """Project BF16 attention vectors. A sliced batch keeps its physical row spacing on both sides."""
        with torch.autocast(vectors.device.type, enabled=False):
            if not vectors.is_contiguous() or (destination is not None and not destination.is_contiguous()):
                # Linear flattens a batch across the gaps left by token slicing, packing the whole range.
                weights = self.weight.t().expand(vectors.shape[0], -1, -1)
                return torch.bmm(vectors, weights, out=destination)
            if destination is None:
                return nn.functional.linear(vectors, self.weight)
            torch.mm(vectors.flatten(0, 1), self.weight.t(), out=destination.flatten(0, 1))
            return destination
