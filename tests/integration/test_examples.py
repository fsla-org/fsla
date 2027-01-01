# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Run the public examples with their own imports and exercise the root API."""

import runpy
from pathlib import Path

import pytest
import torch

import fsla


def test_exports() -> None:
    assert len(set(fsla.__all__)) == len(fsla.__all__)
    for name in fsla.__all__:
        assert getattr(fsla, name) is not None
    assert isinstance(fsla.__version__, str)
    assert isinstance(fsla.softmax(), fsla.SoftmaxActivation)
    assert isinstance(fsla.entmax(1.5), fsla.EntmaxActivation)
    assert isinstance(fsla.HeadFirst(), fsla.ExecutionStrategy)
    assert isinstance(fsla.TokenFirst(64), fsla.ExecutionStrategy)


def test_cpu_reference() -> None:
    runpy.run_path(str(Path(__file__).with_name("cpu_reference.py")), run_name="__main__")


def test_public_operands() -> None:
    topology = fsla.Topology(widths=(16, 16))
    levels = tuple(torch.ones(1, 64, 1, width) for width in topology.widths)
    routes = fsla.RouteFactors.from_levels(topology, read=levels, write=levels)
    assert isinstance(routes.read[0], fsla.ScaledBlock)
    masks, density = fsla.masks_and_density(routes)
    assert isinstance(masks, fsla.Masks) and density.dtype == torch.uint8
    assert torch.equal(fsla.density_of_masks(routes, masks), density)
    state = fsla.dense_state(topology, batch=1, write_heads=1, d_v=32, device="cpu")
    assert isinstance(state, fsla.FSLAState) and state.shape == (1, 1, 256, 33)
    one = tuple(level[:, :1] for level in levels)
    token = torch.ones(1, 1, 1, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="compact"):
        fsla.decode_step(fsla.RouteFactors.from_levels(topology, one, one), token, state)
    with pytest.raises(ValueError, match="multiple"):
        fsla.prefill(routes, torch.ones(1, 64, 1, 7, dtype=torch.bfloat16), masks, density, state=state)


@pytest.mark.cuda
@pytest.mark.parametrize("script", ["stateful_layer.py", "low_level.py", "train_layer.py"])
def test_cuda_example(script: str) -> None:
    runpy.run_path(str(Path(__file__).with_name(script)), run_name="__main__")
