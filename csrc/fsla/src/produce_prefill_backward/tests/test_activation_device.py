# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Exercise the isolated CUDA workers with the test image on the caller stream."""
import ctypes
from pathlib import Path

import pytest
import torch

from csrc.fsla.src.produce_prefill_backward.tests.activation_subject import bind, image_launch
from csrc.fsla.src.produce_prefill_backward.tests.test_activation import _cases, _fixture
from tests.oracle.stored_vjp import saved_vjp

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def launch():
    return image_launch()


def _verify(launch, routing, logical, edges, capacity, replay=False, bias_allowance=0):
    made, gradients = _fixture(routing, logical)
    read, write = (tuple(x.transpose(1, 2) for x in gradients[i::2]) for i in (1, 0))
    expected = saved_vjp(made, routing, read, write)
    call, scratch, z, db, dg, cotangents = bind(launch, routing, made, gradients, logical, edges, capacity,
                                              bias_allowance=bias_allowance)
    call()
    width = expected.shape[2] * expected.shape[3]
    if z.numel():
        assert torch.equal(z[:, :, :width].cpu(), expected.flatten(2).bfloat16())
        assert not z[:, :, width:].any()
    end = routing.layout().packed_router_width
    for bias, part in ((db, expected[..., :end]), (dg, expected[..., end:])):
        if bias is not None:
            assert torch.equal(bias.cpu().double(), part.sum((0, 1)) + 0.25)
    if replay:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        for scale in (0, 1):
            for dst, src in zip(cotangents, gradients, strict=True):
                dst.copy_(src * scale)
            z.fill_(torch.nan)
            scratch.fill_(255)
            db.fill_(1)
            dg.fill_(1)
            graph.replay()
            assert torch.equal(z[:, :, :width].cpu(), (expected * scale).flatten(2).bfloat16())
            assert not z[:, :, width:].any()
            assert torch.equal(torch.cat([db, dg], -1).cpu().double(), expected.sum((0, 1)) * scale + 1)


@pytest.mark.parametrize("routing", list(_cases()))
def test_saved_planes(launch, routing):
    edges = 3 | (4 if routing.bias else 0) | (8 if routing.gain_columns else 0)
    _verify(launch, routing, 69, edges, 2)


@pytest.mark.parametrize("edges", [1, 4, 8, 12, 15])
def test_selected_outputs(launch, edges):
    # Three balanced panels span two batches and reuse the same dirty payload.
    _verify(launch, list(_cases())[4], 4 * 64 + 1, edges, 4, replay=edges == 15)


@pytest.mark.parametrize("capacity", range(1, 10))
def test_bias_refill_and_tail(launch, capacity):
    _verify(launch, list(_cases())[4], capacity * 64 - 5, 15, capacity)


@pytest.mark.parametrize("capacity", [3, 7, 9])
def test_bias_split(launch, capacity):
    _verify(launch, list(_cases())[4], 64 * capacity - 5, 15, capacity,
            replay=True, bias_allowance=2**20)


def _sample(entry, gradients):
    """Replay the first, middle and last physical tile of each actual projection plane on CPU."""
    from fsla.operands.masks import PREFILL, Masks
    from fsla.ops.produce import Produced, _bundle

    made, layout = entry.made, entry.inputs["routing"].layout()
    tiles = made.routes.tokens // 64
    sample = torch.tensor([0, tiles // 2, tiles - 1], device=made.values.device)
    tokens = (sample[:, None] * 64 + torch.arange(64, device=sample.device)).flatten()
    words = (sample[:, None] * 2 + torch.arange(2, device=sample.device)).flatten()

    def mask(row):
        return tuple(None if x is None else x.index_select(2, words).cpu() for x in row)

    masks = Masks(PREFILL, tuple(map(mask, made.masks.read)), mask(made.masks.write))
    planes = [block for pair in zip(made.routes.write, made.routes.read, strict=True) for block in pair]
    digits = [b.data.index_select(2, tokens).cpu() for b in planes]
    scales = [b.scale.index_select(2, tokens).cpu() for b in planes]
    lows = tuple(tuple(lo.index_select(2, tokens).cpu() for lo in blocks) for blocks in made.lo)
    saved = Produced(_bundle(layout, digits, scales), torch.empty(0), masks, torch.empty(0), lows,
                     made.gain.index_select(3, tokens).cpu(), made.maxima.index_select(3, tokens).cpu())
    return saved, [x.index_select(2, tokens).cpu() for x in gradients], tokens


def _hardware_root(x):
    image = Path(__file__).resolve().parents[5] / "tests" / "activation_atom.so"
    run = ctypes.CDLL(str(image)).root_samples
    run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    src = x.cuda().contiguous()
    out = torch.empty_like(src)
    assert run(src.data_ptr(), out.data_ptr(), src.numel(), torch.cuda.current_stream().cuda_stream) == 0
    return out.cpu()


@pytest.mark.parametrize("kind", ["dense-softmax", "alt-entmax1.5", "wide"])
def test_saved_cell(launch, kind, capsys):
    from csrc.fsla.src.produce_prefill_backward.tests.test_activation import _replay
    from measure.backward import prepare
    from measure.cells import by_name
    from measure.cells.layer import build

    spec = by_name("layer-alt-entmax1.5-256x256-T65536-w256-h4-g16-s11" if kind == "wide" else
                   f"layer-{kind}-16x16x16x16-T16384-w2048-q4-h4-g4-dec1-s7430")
    with torch.no_grad():
        entry = prepare("produce_prefill_backward", build(spec))
    inputs = entry.inputs
    routing = inputs["routing"]
    gradients = [v for pair in zip(inputs["write"], inputs["read"], strict=True) for v in pair]
    call, _, z, db, dg, _ = bind(launch, routing, entry.made, gradients, entry.tokens, 15, entry.tokens // 64)
    call()
    sample, cotangents, tokens = _sample(entry, gradients)
    target, _ = _replay(routing, sample, cotangents)
    read, write = (tuple(x.transpose(1, 2) for x in cotangents[i::2]) for i in (1, 0))
    expected = saved_vjp(sample, routing, read, write).flatten(2)
    trace = z.index_select(1, tokens).cpu()
    assert z.isfinite().all() and db.isfinite().all() and dg.isfinite().all()
    width = expected.shape[-1]
    assert not z[..., width:].any()
    # No accuracy ruling here. Check unique owners, inactive support and panel coverage.
    for level, w in enumerate(routing.widths):
        for side in range(1 + routing.read_terms):
            row = side - 1 if side else routing.read_terms
            if sample.masks.entry(row, level) is None:
                continue
            layout = routing.layout()
            span = layout.read_columns(side - 1, level) if side else layout.write_columns(level)
            active = sample.masks.bits(row, level, len(tokens))[..., :w]
            actual = trace[..., :width].unflatten(-1, (sample.routes.write_heads, routing.columns()))
            assert not actual[..., span][~active].any()
    corrected, _ = _replay(routing, sample, cotangents, root=_hardware_root)
    assert torch.equal(corrected, trace)
    with capsys.disabled():
        print(kind, "with device root only", (corrected != trace).sum().item(), "BF16 disagreements")
        for index in (target != trace).nonzero()[:8].tolist():
            x = tuple(index)
            print(kind, "sample index", x, "CPU", target[x].item(), "CUDA", trace[x].item(),
                  "FP64", expected[x].item())
        print(kind, "sampled slots", expected.numel(),
              "CPU/FP64 max absolute", (target[..., :width].double() - expected).abs().max().item(),
              "device/FP64 max absolute", (trace[..., :width].double() - expected).abs().max().item(),
              "CPU/device unequal BF16", (target != trace).sum().item())


def test_gain_only_tied_reader(launch):
    """No writer gain. The write supplies the maximum and a tied read supplies da."""
    _verify(launch, list(_cases())[8], 69, 8, 2)


def test_split_bias_at_stored_partials(launch):
    from measure.backward import prepare
    from measure.cells import by_name
    from measure.cells.layer import build

    cell = by_name("layer-alt-entmax1.5-16x16x16x16-T16384-w2048-q4-h4-g4-dec1-s7430")
    with torch.no_grad():
        entry = prepare("produce_prefill_backward", build(cell))
    inputs = entry.inputs
    gradients = [v for pair in zip(inputs["write"], inputs["read"], strict=True) for v in pair]
    capacity = entry.tokens // 64
    call, scratch, _, db, dg, _ = bind(
        launch, inputs["routing"], entry.made, gradients, entry.tokens, 15, capacity,
        verify=False, bias_allowance=1048576,
    )
    call()
    b, tokens = entry.made.routes.batch, entry.made.routes.tokens
    assert b * tokens == capacity * 64
    columns = db.numel() + dg.numel()
    pitch = (columns + 15) // 16 * 16
    first = b * tokens * pitch * 2
    partials = scratch[first:first + capacity * columns * 4].view(torch.float32).view(capacity, columns)
    actual = torch.cat((db, dg), dim=-1).flatten().cpu().double()
    stored = partials.cpu().double()
    exact = stored.sum(0) + 0.25
    # Conservative error budget for summation within each slice and the ordered finish.
    steps = capacity + 4
    unit = 2 ** -24
    error = steps * unit / (1 - steps * unit) * (stored.abs().sum(0) + 0.25)
    assert torch.all((actual - exact).abs() <= error)
