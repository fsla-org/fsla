# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""Replay the activation workers and FP32 bias exchange on exact stored-operand cases."""
import pytest
import torch

from fsla.operands.masks import PREFILL, Masks, pack_tokens, unpack_tokens
from fsla.ops.produce import Produced, _bundle, _routing
from fsla.routing.producer import Routing, RoutingTerm
from fsla.routing.types import entmax, softmax, tied
from tests.oracle.stored_vjp import saved_vjp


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
    digits, scales, residuals, gradients = [], [], [], []
    masks = [[] for _ in range(layout.read_terms + 1)]
    for i, (width, padded) in enumerate(zip(layout.widths, layout.topology.padded_widths, strict=True)):
        planes = []
        for side in range(layout.read_terms + 1):
            activation = layout.write[i] if not side else layout.terms[side - 1][i]
            if side and layout.read_columns(side - 1, i) is None:
                hi, lo, maximum, words = planes[0][:4]
            else:
                # A distinct rotation per token catches word selection, bit 31 and row pitch errors.
                d = torch.arange(padded)
                rank = (d - token[:, None] - side - i) % width
                valid = (d < width) & live[:, None]
                count = 4 ** ((width.bit_length() - 1) // 2)
                mass = 1 / count
                high = (rank < count).byte() * 255
                low = torch.zeros_like(high, dtype=torch.int8)
                active = rank <= count if activation == entmax(1.5) else rank < count
                if activation == entmax(2):
                    # One mass of 1/2, two of 1/4 and where possible an active rounded zero.
                    mass = 0.5
                    high = torch.where(rank == 0, 255, torch.where(rank < 3, 128, 0)).byte()
                    low[rank == 1] = -127
                    high[rank == 2] = 127
                    low[rank == 2] = 127
                    active = rank < min(4, width)
                maximum = torch.full(shape, mass) * live
                hi = (high * valid).expand(*shape, padded).contiguous()
                lo = (low * valid).expand_as(hi).contiguous().view(torch.uint8)
                words = pack_tokens((active & valid)[None, :, None, :].expand(b, t, h, padded))
                if not i and side in layout.maximum_sides:
                    maxima[:, :, layout.maximum_sides.index(side)] = maximum
            masks[side].append(words if layout.mask_rows[side - 1][i] else None)
            slot = None if i else layout.gain_offsets[side]
            scale = maximum if slot is None else maximum * gains[:, :, slot]
            da = torch.randint(-3, 4, hi.shape, generator=rng).float()
            # A three-digit sparsemax divides by three, including tied uses.
            if width == 3:
                da *= 3
            if layout.mask_rows[side - 1][i]:
                da.masked_fill_(~unpack_tokens(words, t).transpose(1, 2), torch.finfo(da.dtype).max)
            actual = layout.read_activation(side - 1, i) if side else layout.write[i]
            if actual != entmax(2):
                da.masked_fill_((hi == 0) & (lo == 0), torch.finfo(da.dtype).max)
            da[..., width:] = torch.finfo(da.dtype).max
            da[:, :, logical:] = -torch.finfo(da.dtype).max
            planes.append((hi, lo, maximum, words, scale, da))
        for group in (planes[:1], planes[1:]):
            for column, arrays in ((0, digits), (1, residuals), (4, scales), (5, gradients)):
                arrays.append(torch.stack([v[column] for v in group], 2).flatten(1, 2))
    made = Produced(_bundle(layout, digits, scales), torch.empty(0), Masks(PREFILL, masks[1:], masks[0]),
                    torch.empty(0), (tuple(residuals[1::2]), tuple(residuals[::2])), gains, maxima)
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
        hi = block.data[:, index].float()
        lo = made.lo[0 if read else 1][level][:, index].view(torch.int8).float()
        plain = next((s for s in uses if level or slots[s] < 0), None)
        if plain is None:
            maximum = made.maxima[:, :, maximum_slot]
            maximum_slot += 1
        else:
            maximum = (made.routes.read[level].scale[:, plain - 1::g] if plain
                       else made.routes.write[level].scale)
        units = (hi.double() + lo.double() * torch.tensor(1 / 254, dtype=torch.float32)).float()
        p = units * (maximum.unsqueeze(-1) * (1 / 255))
        lanes = min(32, p.shape[-1] // 4)
        tokens = torch.arange(t)
        words = made.masks.entry(side - 1 if side else g, level)
        active = (maximum[..., None] > 0) & (torch.arange(p.shape[-1]) < widths[level])
        if words is not None:
            active &= ((words[:, :, tokens // 32] >> (tokens % 32)[:, None]) & 1).bool()
        if code != 2:
            active &= p != 0
        dp = torch.zeros_like(p)
        for use in uses:
            da = gradients[2 * level + 1][:, use - 1::g] if use else gradients[2 * level]
            da = torch.where(active, da, 0.)
            slot = -1 if level else slots[use]
            if slot < 0:
                dp += da
            else:
                gain = made.gain[:, :, slot, :, None]
                dp = (dp.double() + da.double() * gain.double()).float()
                publish(_butterfly(da, p) * -torch.expm1(-gain), layout.packed_router_width + slot, lanes)
        if code:
            weight = active.float() if code == 2 else root(p) * active
            total = _butterfly(weight)
            mean = _butterfly(weight, dp) * torch.where(total > 0, total, 1.).reciprocal()
        else:
            weight = p
            mean = _butterfly(p, dp)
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
