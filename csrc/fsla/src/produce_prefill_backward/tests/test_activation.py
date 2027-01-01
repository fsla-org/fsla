# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Replay the activation workers and FP32 bias exchange on exact stored-operand cases."""
import pytest
import torch

from fsla.operands.masks import PREFILL, Masks, pack_tokens, unpack_tokens
from fsla.ops.produce import Produced, _bundle, _routing
from fsla.routing.producer import Routing, RoutingTerm
from fsla.routing.types import entmax, softmax, tied
from tests.oracle.stored_vjp import fp32_gamma, saved_vjp


def _cases():
    dense, sparse, root = softmax(), entmax(2), entmax(1.5)
    for widths, levels, terms in (
        ((16,) * 4, (dense,) * 4, 4),
        ((16,) * 4, (dense, root) * 2, 4),
        ((16,) * 3, (root, dense, root), 4),
        ((256, 256), (root, dense), 1),
    ):
        yield Routing(widths, RoutingTerm(levels), (RoutingTerm(levels),) * terms, bias=True)
    yield Routing((3, 5, 17, 65), RoutingTerm((sparse, root, dense, root)),
                  (RoutingTerm((tied(), root, tied(), sparse), gain=False),
                   RoutingTerm((sparse, tied(), root, tied()))), bias=True)
    yield Routing((1, 33, 129), RoutingTerm((dense, sparse, dense), gain=False),
                  (RoutingTerm((tied(), tied(), sparse), gain=False),))
    yield Routing((256,), RoutingTerm((sparse,)), (RoutingTerm((tied(),)),) * 16, bias=True)
    yield Routing((16,), RoutingTerm((sparse,)), (RoutingTerm((tied(),)),) * 16, bias=True)
    yield Routing((16,), RoutingTerm((sparse,), gain=False), (RoutingTerm((tied(),), gain=True),))
    for kind in (dense, root):
        yield Routing((15,), RoutingTerm((kind,)), (RoutingTerm((kind,)),), bias=True)
    # Both parities of every column span, including the second vector at 128.
    spans = RoutingTerm((dense, root, dense))
    yield Routing((6, 7, 130), spans, (spans,), bias=True)


def _fixture(routing, logical):
    """Dyadic probabilities and cotangents isolate the ownership and reduction program."""
    layout = routing.layout()
    b, h, t = 2, 2, -(-logical // 64) * 64
    shape = (b, h, t)
    rng = torch.Generator().manual_seed(914)
    token = torch.arange(t)
    live = token < logical
    gains = torch.randint(0, 2, (b, h, layout.gain_columns, t), generator=rng).float() * 64 * live
    maxima = torch.empty(b, h, len(layout.maximum_sides), t)
    digits, scales, gradients = [], [], []
    masks = [[] for _ in range(layout.read_terms + 1)]
    for i, (width, padded) in enumerate(zip(layout.widths, layout.topology.padded_widths, strict=True)):
        planes = []
        for side in range(layout.read_terms + 1):
            activation = layout.write[i] if not side else layout.terms[side - 1][i]
            if side and layout.read_columns(side - 1, i) is None:
                bytes_, maximum, words = planes[0][:3]
            else:
                # A distinct rotation per token catches word selection, bit 31 and row pitch errors.
                d = torch.arange(padded)
                rank = (d - token[:, None] - side - i) % width
                valid = (d < width) & live[:, None]
                count = 4 ** ((width.bit_length() - 1) // 2)
                mass = 1 / count
                high = (rank < count).byte() * 255
                active = rank <= count if activation == entmax(1.5) else rank < count
                if activation == entmax(2):
                    # Keep gains dyadic and include a live bit with a zero byte.
                    mass = 1.0 if width == 1 else 0.5
                    high = (rank < min(2, width)).byte() * 255
                    active = rank < min(4, width)
                maximum = torch.full(shape, mass) * live
                bytes_ = (high * valid).expand(*shape, padded).contiguous()
                words = pack_tokens((active & valid)[None, :, None, :].expand(b, t, h, padded))
                if not i and side in layout.maximum_sides:
                    maxima[:, :, layout.maximum_sides.index(side)] = maximum
            masks[side].append(words if layout.mask_rows[side - 1][i] else None)
            slot = None if i else layout.gain_offsets[side]
            scale = maximum if slot is None else maximum * gains[:, :, slot]
            da = torch.randint(-3, 4, bytes_.shape, generator=rng).float()
            # A three-digit sparsemax divides by three, including tied uses.
            if width == 3:
                da *= 3
            if layout.mask_rows[side - 1][i]:
                da.masked_fill_(~unpack_tokens(words, t).transpose(1, 2), torch.finfo(da.dtype).max)
            actual = layout.read_activation(side - 1, i) if side else layout.write[i]
            if actual != entmax(2):
                da.masked_fill_(bytes_ == 0, torch.finfo(da.dtype).max)
            da[..., width:] = torch.finfo(da.dtype).max
            da[:, :, logical:] = -torch.finfo(da.dtype).max
            planes.append((bytes_, maximum, words, scale, da))
        for group in (planes[:1], planes[1:]):
            for column, arrays in ((0, digits), (3, scales), (4, gradients)):
                arrays.append(torch.stack([v[column] for v in group], 2).flatten(1, 2))
    made = Produced(_bundle(layout, digits, scales), torch.empty(0), Masks(PREFILL, masks[1:], masks[0]),
                    torch.empty(0), gains, maxima)
    return made, gradients


def _butterfly(values, other=None):
    """Replay the first-level FFMA, then the register tree and the two-sided lane shuffles."""
    lanes = min(32, values.shape[-1] // 4)

    def fragment(v):
        return v.unflatten(-1, (-1, lanes, 4)).transpose(-1, -2).flatten(-3, -2)

    x = fragment(values)
    if other is not None:
        lo, hi = x.chunk(2, dim=-2)
        a, b = fragment(other).chunk(2, dim=-2)
        x = (lo.double() * a.double() + (hi * b).double()).float()
    while x.shape[-2] > 1:
        a, b = x.chunk(2, dim=-2)
        x = a + b
    x = x.squeeze(-2)
    distance = lanes // 2
    while distance:
        x = x + x[..., torch.arange(lanes) ^ distance]
        distance //= 2
    return x[..., :1]


def _partials(values, lanes):
    """Token group g owns g, g+groups, ... of a physical tile."""
    groups = 128 // lanes
    x = values.unflatten(2, (-1, 64 // groups, groups))
    partial = torch.zeros_like(x[:, :, :, 0])
    for row in x.unbind(3):
        partial += row
    while partial.shape[3] > 1:
        a, b = partial.chunk(2, dim=3)
        partial = a + b
    return partial.squeeze(3)


def _replay(routing, made, gradients, root=torch.sqrt):
    layout = routing.layout()
    widths, codes, slots = _routing(layout)
    b, h, t = made.routes.batch, made.routes.write_heads, made.routes.tokens
    g = layout.read_terms
    pitch = -(-(routing.columns() * h) // 16) * 16
    z = torch.zeros(b, t, pitch, dtype=torch.bfloat16)
    partials = torch.empty(b, h, t // 64, routing.columns())
    owned = set()
    column = maximum_slot = 0

    def publish(data, start, lanes):
        stop = start + data.shape[-1]
        assert owned.isdisjoint(range(start, stop))
        owned.update(range(start, stop))
        for writer in range(h):
            base = writer * routing.columns()
            z[:, :, base + start:base + stop] = data[:, writer]
        partials[..., start:stop] = _partials(data, lanes)

    for row, code in enumerate(codes):
        if code < 0:
            continue
        side, level = divmod(row, len(widths))
        uses = [side] if side else [s for s in range(g + 1) if not s or codes[s * len(widths) + level] < 0]
        read = side > 0
        block = (made.routes.read if read else made.routes.write)[level]
        index = slice(side - 1, None, g) if read else slice(None)
        units = block.data[:, index].float() * (1 / 255)
        plain = next((s for s in uses if level or slots[s] < 0), None)
        if plain is None:
            maximum = made.maxima[:, :, maximum_slot]
            maximum_slot += 1
        else:
            maximum = (made.routes.read[level].scale[:, plain - 1::g] if plain
                       else made.routes.write[level].scale)
        p = units * maximum.unsqueeze(-1)
        lanes = min(32, p.shape[-1] // 4)
        tokens = torch.arange(t)
        words = made.masks.entry(side - 1 if side else g, level)
        active = (maximum[..., None] > 0) & (torch.arange(p.shape[-1]) < widths[level])
        if words is not None:
            active &= ((words[:, :, tokens // 32] >> (tokens % 32)[:, None]) & 1).bool()
        contributes = active if code == 2 else active & (units != 0)
        dp = torch.zeros_like(p)
        for use in uses:
            da = gradients[2 * level + 1][:, use - 1::g] if use else gradients[2 * level]
            da = torch.where(contributes, da, 0.)
            slot = -1 if level else slots[use]
            if slot < 0:
                dp += da
            else:
                gain = made.gain[:, :, slot, :, None]
                dp = (dp.double() + da.double() * gain.double()).float()
                publish(_butterfly(torch.where(units != 0, da, 0.), p) * -torch.expm1(-gain),
                        layout.packed_router_width + slot, lanes)
        weight = active.float() if code == 2 else root(p) * active if code else units * active
        total = _butterfly(weight)
        inverse = torch.where(total > 0, total, 1.).reciprocal()
        mean = _butterfly(weight, dp) * inverse
        if not code:
            weight = weight * inverse
        width = widths[level]
        publish((weight * (dp - mean))[..., :width], column, lanes)
        column += width
    assert owned == set(range(routing.columns())) and maximum_slot == made.maxima.shape[2]
    return z, partials


def _accumulate(partials, initial):
    slots = torch.zeros(4, *initial.shape)
    for i, tile in enumerate(partials.transpose(1, 2).flatten(0, 1)):
        slots[i % 4] += tile
    return initial + ((slots[0] + slots[2]) + (slots[1] + slots[3]))


def _check_published(actual, expected, error):
    """Round the endpoints once. Slots in a single BF16 bin still require bitwise agreement."""
    lower = (expected - error).bfloat16()
    upper = (expected + error).bfloat16()
    outside = (actual < lower) | (actual > upper) | ~actual.isfinite()
    assert not outside.any(), f"{outside.sum().item()} BF16 gradients outside the FP32 rounding interval"


def _bias_interval(expected, error, initial):
    tiles = expected.shape[0] * (expected.shape[1] // 64)
    # Use the producer oracle's tile and finish bound, including the existing destination.
    magnitude = (expected.abs() + error).sum((0, 1))
    rounding = torch.where(magnitude != 0, fp32_gamma(64 + tiles + 4) * (magnitude + abs(initial)), 0.)
    return expected.sum((0, 1)) + initial, error.sum((0, 1)) + rounding


def test_publication_interval_keeps_exact_zeros_and_unambiguous_roundings():
    expected = torch.tensor([0., 0., 1.], dtype=torch.float64)
    error = torch.tensor([0., 2.0 ** -22, 2.0 ** -22], dtype=torch.float64)
    actual = torch.tensor([0., 2.0 ** -23, 1.], dtype=torch.bfloat16)
    _check_published(actual, expected, error)
    for index, bad in enumerate((2.0 ** -23, 2.0 ** -21, 1. + 2.0 ** -7)):
        wrong = actual.clone()
        wrong[index] = bad
        with pytest.raises(AssertionError, match="1 BF16 gradients"):
            _check_published(wrong, expected, error)


def test_softmax_normalizes_surviving_digits_without_changing_gain_derivative():
    term = RoutingTerm((softmax(),))
    routing = Routing((3,), term, (term,))
    made, gradients = _fixture(routing, logical=1)
    made.routes.write[0].data[:, :, 0, :3] = torch.tensor([255, 128, 0], dtype=torch.uint8)
    made.maxima[:, :, 0, 0] = 0.25
    made.gain[:, :, 0, 0] = 2
    gradients[0][:, :, 0, :3] = torch.tensor([3., -2., torch.finfo(torch.float32).max])
    read, write = (tuple(x.transpose(1, 2) for x in gradients[i::2]) for i in (1, 0))
    expected = saved_vjp(made, routing, read, write)
    p = torch.tensor([255., 128., 0.], dtype=torch.float64) / 383
    dp = torch.tensor([6., -4., 0.], dtype=torch.float64)
    dz = p * (dp - p @ dp)
    torch.testing.assert_close(expected[:, 0, :, :3], dz.expand(2, 2, 3))
    gain = 0.25 * (3. - 2. * 128 / 255) * -torch.expm1(torch.tensor(-2., dtype=torch.float64))
    torch.testing.assert_close(expected[:, 0, :, 6], gain.expand(2, 2))
    z, _ = _replay(routing, made, gradients)
    assert torch.equal(z[:, :1, :16], expected[:, :1].flatten(2).bfloat16())


@pytest.mark.parametrize("routing", list(_cases()))
def test_activation_workers(routing):
    made, gradients = _fixture(routing, 69)
    z, partials = _replay(routing, made, gradients)
    read, write = (tuple(x.transpose(1, 2) for x in gradients[i::2]) for i in (1, 0))
    expected = saved_vjp(made, routing, read, write)
    width = expected.shape[2] * expected.shape[3]
    assert torch.equal(z[:, :, :width], expected.flatten(2).bfloat16())
    assert not z[:, :, width:].any() and not z[:, 69:].any()
    assert torch.equal(partials.double(), expected.unflatten(1, (-1, 64)).sum(2).transpose(1, 2))
    initial = torch.full(expected.shape[2:], 0.25)
    assert torch.equal(_accumulate(partials, initial).double(), expected.sum((0, 1)) + initial)
