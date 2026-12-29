# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE CONTRACT: one op, one slot, and a bundle that is tensors all the way down.

The reduction theorem says the public surface is linear attention's contract plus ONE
new concept. That is a claim about a SHAPE, and a shape claim rots quietly -- a knob
creeps back onto a constructor, a plan type reappears at the top level, a declaration
users could disagree with reappears on a record of tensors -- with nothing failing.

This is what fails. Each row holds one property of the contract and is
FAIL-DEMONSTRABLE in the way this tree requires: plant the violation, observe the
refusal, restore. Where a row asserts that something is REFUSED, the refusal itself is
the observation.

Everything here runs on the CPU except the three rows marked ``cuda``: the surface is a
surface, and a row that needed a device would be testing the kernel. The three that do
are the ones about the SEAM -- the summary pass a plan is derived from is a CUDA kernel
with no CPU path by design, and executing a synthetic plan means executing.
"""
from __future__ import annotations

import dataclasses
import importlib

import pytest
import torch

import fsla
from fsla.ops.produce import produce_prefill
from fsla.routing import quant
from fsla.routing.factors import RouteFactors
from fsla.routing.quant import ScaledBlock


def _routes(*, widths=(4, 4), hidden=32, heads=2, read=None, **kwargs):
    """A layer over a declared routing, softmax on the write side and by default on the read: the producer is the
    layer's."""
    D = len(widths)
    read = ((fsla.softmax(),) * D,) if read is None else read
    routing = fsla.Routing(topology=tuple(widths), write=fsla.RoutingTerm((fsla.softmax(),) * D),
                           read=tuple(fsla.RoutingTerm(levels) for levels in read), **kwargs)
    return fsla.FSLA(routing, hidden_size=hidden, num_heads=heads, d_v=32)


def _x(layer, *, B=2, T=6, dtype=torch.float64):
    return torch.randn(B, T, layer.hidden_size, dtype=dtype)


def _factors(layer, **kwargs) -> RouteFactors:
    """The routes of a stretch of tokens, from the layer's producer."""
    x = _x(layer, **kwargs)
    return produce_prefill(x, layer.routing, layer._weights(x))[0]


def _validate(routes, v) -> None:
    """One walk of prefill validation over `(routes, v)`: the prefill call's `validate_context`, which is where
    the bundle contract is gated, before any fact is found."""
    from fsla.ops.prefill import validate_context

    validate_context(_context(routes, v))


def _context(routes, values):
    """The call's context: the bundle's own bits as the PREFILL-layout masks (validation reads the masks' shapes) (a non-bundle
    is the type refusal's, which speaks before the masks are read)."""
    from fsla.ops.prefill import PrefillContext

    if not isinstance(routes, RouteFactors) or not isinstance(values, torch.Tensor):
        return PrefillContext(routes=routes, values=values, masks=None, density=None)
    masks, density = fsla.masks_and_density(routes)
    return PrefillContext(routes=routes, values=values, masks=masks, density=density)


def _admitted(routes, v) -> None:
    """Prefill accepts the operands: everything about the bundle passed and `validate_context` returned (a
    prefill is refused by name where its descriptor is made, not here)."""
    with torch.no_grad():
        _validate(routes, v)


def _oracle(routes, v):
    from fsla.oracle.naive import naive_fsla

    _, write = routes.dequantized()
    y, _ = naive_fsla(v, routes.dequantized()[0], write, routes.topology, None)
    return y


# ---------------------------------------------------------------------------
# The bundle is a record of tensors, and its invariants are structural
# ---------------------------------------------------------------------------


def test_a_well_formed_hand_built_bundle_is_legal():
    """A bundle can be built from logical levels and a topology."""
    producer = _routes()
    factors = _factors(producer)
    hand_built = RouteFactors.from_levels(factors.topology, *factors.dequantized())
    v = torch.randn(2, 6, 2, 8, dtype=torch.float64)
    _admitted(hand_built, v)
    assert torch.isfinite(_oracle(hand_built, v)).all()


@pytest.mark.parametrize("break_it,message", [
    ("width", "wide but the aligned topology"),
    ("levels", "one block per routing level"),
    ("prefix", "a side's routing levels share one"),
    ("form", "in the u8 rows form"),
    ("dtype", "plane-major torch.uint8"),
    ("scale_shape", "is the rows' maxima"),
    ("scale_stride", "scale must be contiguous"),
])
def test_a_malformed_hand_built_bundle_is_refused_by_its_structure(break_it, message):
    """Check the structural invariants of a hand-built bundle.

    Deliberately NOT among them: unit-sum-ness. No level is required to sum to one
    (docs/specs/interface/operands.md), and conformance fixtures plant amplitudes of any
    magnitude on purpose.
    """
    import dataclasses

    producer = _routes()
    f = _factors(producer)
    read, write = list(f.read), list(f.write)

    def rebuilt(block, **changes):
        return ScaledBlock(**{**{name: getattr(block, name) for name in ("data", "scale", "form", "width")}, **changes})

    with pytest.raises((ValueError, TypeError), match=message):
        if break_it == "width":
            read[0] = rebuilt(read[0], width=2)
        elif break_it == "levels":
            read = read[:1]
        elif break_it == "prefix":
            write[1] = rebuilt(write[1], data=write[1].data[:1], scale=write[1].scale[:1])
        elif break_it == "form":
            #: every level's rows are the ROWS form: plant another form over the same rows
            write[0] = dataclasses.replace(write[0], form=quant.Form("other rows", torch.uint8, signed=False, top=255.0))
        elif break_it == "dtype":
            #: every level's rows have one stored type, u8: plant another
            write[0] = rebuilt(write[0], data=write[0].data.to(torch.float16))
        elif break_it == "scale_stride":
            write[0] = rebuilt(write[0], scale=torch.stack([write[0].scale] * 2, dim=-1)[..., 0])
        elif break_it == "scale_shape":
            write[0] = rebuilt(write[0], scale=write[0].scale[0])
        RouteFactors(topology=f.topology, read=read, write=write)


def _grouped(heads, write_heads, *, B=2, T=6):
    """A hand-built bundle of ``heads`` term planes over ``write_heads`` write heads, the layer's topology."""
    base, gen = _factors(_routes()).topology, torch.Generator().manual_seed(11)
    topology = dataclasses.replace(base, read=base.read * max(heads // write_heads, 1))

    def side(h):
        return tuple(torch.rand((B, T, h, w), generator=gen).softmax(-1) for w in topology.widths)

    return RouteFactors.from_levels(topology, side(heads), side(write_heads))


def test_a_bundle_has_one_plane_per_head_and_term():
    """READ TERMS (docs/specs/interface/bundle.md): the read side at H term planes, the write side at H_w write heads,
    each write head read by H / H_w consecutive term planes."""
    routes = _grouped(4, 2)
    assert (routes.term_planes, routes.write_heads, routes.read_terms) == (4, 2, 2)
    assert routes.write[0].scale.shape == (2, 2, 6) and routes.read[0].scale.shape == (2, 4, 6)


def test_a_grouped_layer_produces_its_read_terms_each_by_its_own_tuple():
    """THE ROUTING'S G READ TERMS (docs/specs/interface/routing.md): the topology's ``G`` term planes read each write head,
    term ``g`` by the routing's ``g``-th read tuple -- a tied entry its write head's rows on that level -- and the
    producer's bundle is the grouped one the prefill admits."""
    layer = _routes(read=((fsla.softmax(), fsla.softmax()), (fsla.tied(), fsla.softmax()))).double()
    assert layer.read_terms == 2 and layer.o_proj.in_features == 2 * 32
    x = _x(layer)
    routes, values, masks, density = produce_prefill(x, layer.routing, layer._weights(x))
    assert (routes.term_planes, routes.write_heads, routes.read_terms) == (4, 2, 2)
    read, write = routes.dequantized()
    #: term plane w * 2 + 1 shares its first solve with write head w. Their gains can differ.
    torch.testing.assert_close(read[0][:, :, 1::2] / read[0][:, :, 1::2].amax(-1, keepdim=True),
                               write[0] / write[0].amax(-1, keepdim=True), rtol=0, atol=1 / 255)
    assert not torch.equal(read[1][:, :, 1::2], write[1]), "the untied term's level is its own solve"
    _admitted(routes, values.double())
    assert tuple(density.shape) == (2, 2, 3, 2)


def test_the_layers_read_terms_is_the_count_of_the_routings_read_tuples():
    two = ((fsla.softmax(), fsla.softmax()), (fsla.tied(), fsla.tied()))
    assert _routes(read=two).read_terms == 2
    assert _routes(read=((fsla.softmax(), fsla.softmax()),) * 3).read_terms == 3


def test_the_write_heads_must_divide_the_term_planes():
    with pytest.raises(ValueError, match="H_w must divide the term planes"):
        _grouped(3, 2)


@pytest.mark.parametrize(("batch", "heads"), [(1, 2), (2, 1)])
def test_prefill_checks_both_state_axes_before_dispatch(batch, heads):
    from fsla.ops.prefill import validate_context

    routes = _grouped(heads, heads, B=batch)
    values = torch.zeros(batch, routes.tokens, heads, 8)
    context = _context(routes, values)
    state = fsla.dense_state(routes.topology, batch=batch, write_heads=heads, d_v=8, device="cpu")
    validate_context(dataclasses.replace(context, state=state))
    swapped = fsla.dense_state(routes.topology, batch=heads, write_heads=batch, d_v=8, device="cpu")
    with pytest.raises(ValueError, match="batch and write heads"):
        validate_context(dataclasses.replace(context, state=swapped))


def test_prefill_accepts_multiple_terms():
    """The prefill's kernels process all terms -- the values a write head's, the bundle's rows its term planes' -- so its
    fast-fail admits a grouped bundle (the decode step does too: G is a compiled axis of its arms)."""
    _admitted(_grouped(4, 2), torch.randn(2, 6, 2, 8, dtype=torch.float64))


@pytest.mark.parametrize("planted", [-1e-3, -(2.0 ** -151), float("nan"), float("inf"), 2.0 ** 130])
def test_the_factory_refuses_an_entry_its_form_does_not_hold(planted):
    """Check the sign even when fp32 would round to negative zero, and reject overflow into the fp32 scale."""
    topology = _factors(_routes()).topology
    good = tuple(torch.rand(1, 2, 2, w, dtype=torch.float64) for w in topology.widths)
    bad = (good[0].clone(),) + good[1:]
    bad[0][0, 0, 0, 0] = planted
    with pytest.raises(ValueError, match="form holds nonnegative, finite entries"):
        RouteFactors.from_levels(topology, good, bad)
    with pytest.raises(ValueError, match="form holds nonnegative, finite entries"):
        quant.ROWS.quantize(bad[0])


def test_tiny_positive_rows_keep_their_maximum_digit_beside_zero_rows():
    """Check the stored bytes directly so a shared quantization error cannot hide in the reference."""
    from fsla.routing.types import Topology

    maxima = torch.tensor([0., 2.0 ** -126, 2.0 ** -110, 2.0 ** -100, 1e-30, 1., 2.0 ** 110])
    level = maxima.view(1, -1, 1, 1) * torch.tensor([1., 0.5, 0.])
    bundle = RouteFactors.from_levels(Topology.opaque((3,)), (level,), (level,))
    expected = torch.tensor([[0, 0, 0]] + [[255, 128, 0]] * (len(maxima) - 1), dtype=torch.uint8)
    for block in (bundle.read[0], bundle.write[0]):
        assert torch.equal(block.scale[0, 0], maxima)
        assert torch.equal(block.data[0, 0, :len(maxima), :3], expected)


def test_the_form_checks_low_precision_signs_even_without_a_native_comparison():
    row = torch.tensor([0., 0.5, 1.], dtype=torch.float8_e4m3fn).view(1, 1, 1, 3)
    data, _ = quant.ROWS.quantize(row)
    assert data[0, 0, 0, :3].tolist() == [0, 128, 255]
    with pytest.raises(ValueError, match="form holds nonnegative, finite entries"):
        quant.ROWS.quantize((-row.float()).to(row.dtype))


def test_a_zero_digit_is_a_zero_at_every_level():
    """docs/specs/interface/operands.md: a level's rows are u8 with no floor under them -- a zero digit dequantizes to an exact
    zero in a live row, and a dead row (scale 0) stays zero."""
    from fsla.routing import quant

    scale = torch.tensor([2.0, 0.0]).view(1, 1, 2)
    data = quant.plane_major(torch.tensor([[255, 0, 3], [0, 0, 0]], dtype=torch.uint8).view(1, 2, 1, 3))
    rows = quant.ROWS.dequantize(data, scale, 3)[0, :, 0]
    assert rows[0, 1] == 0.0 and rows[0, 0] == 2.0 and torch.equal(rows[1], torch.zeros(3))


def test_rows_are_u8_at_every_depth():
    """The producer writes u8 rows at every depth, each against its own max (the bundle carries no flag); a row of any other
    type is refused, and a deep bundle dequantizes to its levels within half a digit a row."""
    from fsla.routing.types import Topology

    deep = Topology.opaque((4, 4, 4))
    level = torch.rand(1, 2, 1, 4, dtype=torch.float64) + 0.1
    bundle = RouteFactors.from_levels(deep, (level,) * 3, (level,) * 3)
    assert all(row.dtype is torch.uint8 for row in bundle.read_rows + bundle.write_rows)
    for got in bundle.dequantized()[0]:
        top = level.amax(-1, keepdim=True)
        assert ((got.double() - level).abs() <= top / 510 * (1 + 2 ** -20)).all()
    with pytest.raises(ValueError, match="torch.uint8"):
        ScaledBlock(data=bundle.read[1].data.to(torch.float16), scale=bundle.read[1].scale, form=quant.ROWS, width=4)


def test_one_token_prefill_requires_the_full_routing_layout():
    layer = _routes(widths=(13, 35))
    tiled = _factors(layer, T=1)
    compact = RouteFactors.from_levels(tiled.topology, *tiled.dequantized(), decode=True)
    values = torch.ones(2, 1, 2, 8, dtype=torch.bfloat16)
    _admitted(tiled, values)
    with pytest.raises(ValueError, match="prefill requires full routing tiles"):
        _validate(compact, values)


def test_the_op_refuses_anything_that_is_not_a_bundle():
    """The op requires a complete routing bundle."""
    producer = _routes()
    factors = _factors(producer)
    v = torch.randn(2, 6, 2, 8, dtype=torch.float64)
    with pytest.raises(TypeError, match="RouteFactors"):
        _validate(factors.read_rows, v)
    #: The well-formed call is the control: the refusal above must be about the TYPE,
    #: not about this fixture being unrunnable.
    _admitted(factors, v)


def test_the_op_takes_the_values_raw_and_refuses_a_block_in_their_place():
    """The value stream is v_proj's output as it is (docs/specs/interface/operands.md): a floating ``[B, T, H_w, d_v]`` tensor
    is admitted, and a routing level's block in its place is refused by name."""
    from fsla.ops.prefill import validate_context

    factors = _factors(_routes())
    v = torch.randn(2, 6, 2, 8, dtype=torch.float64)
    with pytest.raises(TypeError, match="values RAW"):
        validate_context(_context(factors, factors.write[0]))
    _admitted(factors, v)


def test_the_bundle_carries_v_shape_disagreement_to_the_caller_not_to_the_kernel():
    """The TOKEN ADDRESSING must agree; the value width is not a disagreement at all.

    `d_v` is `v`'s own width -- the routing carries no value geometry -- so a
    different one is a different model, not a mismatch, and the op reads it. What
    the bundle does pin is `[B, T, H_w]` (the values are a write head's), and a `v` that
    disagrees there is refused with the expected prefix in the message rather than handed to a kernel.
    """
    producer = _routes()
    factors = _factors(producer)
    with pytest.raises(ValueError, match=r"\[B, T, H_w\]=\(2, 6, 2\)"):
        _validate(factors, torch.randn(2, 5, 2, 8, dtype=torch.float64))
    #: the control: the same call at a width the bundle never declared is admitted (a whole number of the op's 8-channel
    #: pieces: the op's own law, docs/specs/interface/two-contracts.md#unaligned-edge, refuses any other).
    _admitted(factors, torch.randn(2, 6, 2, 16, dtype=torch.float64))


# ---------------------------------------------------------------------------
# The one slot
# ---------------------------------------------------------------------------


def test_a_producer_outside_the_framework_still_emits_the_format_or_nothing():
    """A module may construct a bundle from logical levels. Layer construction requires a routing declaration."""
    from fsla.routing.types import Topology

    class Uniform(torch.nn.Module):
        hidden_size, num_heads = 32, 2
        topology = Topology.opaque((4,))

        def forward(self, stream):
            B, T = stream.shape[0], stream.shape[1]
            level = torch.full((B, T, 2, 4), 0.25, dtype=stream.dtype)
            return RouteFactors.from_levels(self.topology, (level,), (level.clone(),))

    producer = Uniform()
    factors = producer(_x(producer))
    assert factors.read_rows[0].dtype is torch.uint8 and factors.write_rows[0].dtype is torch.uint8
    assert torch.equal(factors.read_rows[0], torch.full_like(factors.read_rows[0], 255)), "a flat dense row is all 255"
    v = torch.randn(2, 6, 2, 8, dtype=torch.float64)
    _admitted(factors, v)
    assert torch.isfinite(_oracle(factors, v)).all()
    with pytest.raises(TypeError, match="declared routing"):
        fsla.FSLA(producer, hidden_size=32, num_heads=2, d_v=8)
    with pytest.raises(TypeError):
        RouteFactors(topology=producer.topology, read=factors.read_rows,
                     write=factors.write_rows)  # a level-side is a scaled block, never bare rows


def test_a_layer_without_a_declared_routing_is_refused_at_construction():
    """Construction-time validation, so an unbuildable model fails on the line that
    built it rather than inside a forward several frames away.

    PLANTED VIOLATION: a module where the declaration goes.
    """
    with pytest.raises(TypeError, match="declared routing"):
        fsla.FSLA(torch.nn.Identity(), hidden_size=32, num_heads=2)


def test_one_producer_covers_many_levels_in_the_order_they_were_declared():
    """One solve group, one instance, and the level order is the order the widths
    were declared in: the bundle's logical topology is the declaration, its blocks written in the aligned one
    (docs/specs/state/format.md#two-topologies)."""
    producer = _routes(widths=(4, 6))
    assert producer.routing.topology.widths == (4, 6)
    factors = _factors(producer)
    assert factors.topology.widths == (4, 6) and factors.aligned_topology.widths == (16, 16)
    assert [block.width for block in factors.read] == [16, 16]
    assert [rows.shape[-1] for rows in factors.read_rows] == [4, 6]


# ---------------------------------------------------------------------------
# Packing belongs to the producer
# ---------------------------------------------------------------------------


def test_the_public_levels_are_the_formats_rows_dequantized():
    """Each public level reconstructs the u8 rows at the stored scale."""
    producer = _routes(widths=(4, 6))
    factors = _factors(producer)
    read, _ = factors.dequantized()
    for level, (rows, scale, public) in enumerate(zip(factors.read_rows, factors.scales("read"), read)):
        assert rows.dtype is torch.uint8 and tuple(rows.shape) == tuple(public.shape)
        assert torch.equal(rows.amax(dim=-1), torch.full_like(rows.amax(dim=-1), 255)), (
            f"level {level}'s rows are not unit-max")
        assert torch.allclose((rows.float() / 255 * scale.transpose(1, 2).unsqueeze(-1)).to(public.dtype), public.detach()), (
            f"level {level}'s public level is not its rows dequantized")


# ---------------------------------------------------------------------------
# The decay-source slot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scope", ["state", "global"])
def test_every_learned_decay_scope_emits_the_same_dial_shape(scope):
    """The scopes differ in degrees of freedom, never in what the recurrence reads."""
    source = fsla.LearnedDecay(2 ** -8, widths=(4, 6), num_heads=2, scope=scope)
    dials = source().dials
    assert [tuple(d.shape) for d in dials] == [(2, 4), (2, 6)]
    assert all(((d >= 0) & (d < 1)).all() for d in dials)


def test_a_constant_decay_source_has_no_parameters_and_reaches_the_target_rate():
    source = fsla.ConstantDecay(2 ** -8, widths=(4, 4), num_heads=2)
    assert list(source.parameters()) == [], "a user-fixed rate must not be optimized"
    product = source().dials[0][0, 0] * source().dials[1][0, 0]
    assert torch.isclose(product, torch.tensor(2.0 ** -8))


def test_a_decay_source_sized_for_another_topology_is_refused_at_construction():
    """PLANTED VIOLATION: the right source, the wrong widths."""
    producer = _routes(widths=(4, 4))
    with pytest.raises(ValueError, match="widths"):
        fsla.FSLA(producer.routing, hidden_size=32, num_heads=2,
                  decay=fsla.LearnedDecay(widths=(4, 6), num_heads=2))
    fsla.FSLA(producer.routing, hidden_size=32, num_heads=2, decay=fsla.LearnedDecay(widths=(4, 4), num_heads=2))


@torch.no_grad()
def test_prefill_validates_the_decay_against_the_routing_before_dispatch():
    routes = _factors(_routes())
    values = torch.ones(2, 6, 2, 8, dtype=torch.bfloat16)
    decay = fsla.ConstantDecay(2 ** -8, widths=(4, 6), num_heads=2)()
    with pytest.raises(ValueError, match="must have width 4"):
        fsla.prefill(routes, values, *fsla.masks_and_density(routes), decay=decay)


def test_a_decode_step_with_a_decay_is_refused_by_name_before_any_operand_is_read():
    """The decay is in the interface and no v1 call runs it (docs/specs/interface/decay.md): the step names it first, reading
    nothing else, so no operand, device or descriptor is needed to see the refusal."""
    decay = fsla.ConstantDecay(2 ** -8, widths=(4, 4), num_heads=2)()
    with pytest.raises(NotImplementedError, match="decode_step refuses a decay .*Pass decay=None"):
        fsla.decode_step(None, None, None, decay=decay)


def test_every_public_name_is_given_by_the_module_that_defines_it_when_first_asked_for():
    """`fsla/__init__.py` loads no module (the build's targets name what a module imports,
    docs/guides/build-graph.md#python): each name in `__all__` is its `_EXPORTS` module's own, `dir` lists them all, and a name
    outside them is an `AttributeError`."""
    exports = fsla._EXPORTS
    assert set(exports) == set(fsla.__all__) - {"__version__"}
    for name, module in exports.items():
        assert getattr(fsla, name) is getattr(importlib.import_module(module), name)
    assert set(fsla.__all__) <= set(dir(fsla))
    with pytest.raises(AttributeError):
        _ = fsla.no_such_name


# ---------------------------------------------------------------------------
# Public call boundaries
# ---------------------------------------------------------------------------


def test_layer_constructor():
    import inspect

    signature = inspect.signature(fsla.FSLA.__init__)
    assert list(signature.parameters) == [
        "self", "routing", "hidden_size", "num_heads",
        "d_v", "decay", "layer_idx", "execution"]
    for name in ("hidden_size", "num_heads", "d_v", "decay", "layer_idx", "execution"):
        assert signature.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY


def test_public_call_signatures():
    import inspect

    op = inspect.signature(fsla.prefill).parameters
    assert list(op) == ["routes", "values", "masks", "density", "state", "decay"]
    assert op["density"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD and op["density"].default is inspect.Parameter.empty
    assert all(op[name].kind is inspect.Parameter.KEYWORD_ONLY for name in ("state", "decay"))
    assert op["state"].default is None and op["decay"].default is None
    step = inspect.signature(fsla.decode_step).parameters
    assert list(step) == ["routes", "values", "state", "decay"]
    assert step["decay"].kind is inspect.Parameter.KEYWORD_ONLY and step["decay"].default is None
    forward = inspect.signature(fsla.FSLA.forward).parameters
    assert list(forward) == ["self", "hidden_states", "continuation"]
    assert forward["continuation"].default is None
    assert {"dense_state", "FSLAState"} <= set(fsla.__all__)


@pytest.mark.parametrize("decode", [False, True])
def test_training_mode_refuses_before_production_even_without_gradients(monkeypatch, decode):
    from fsla.ops.validation import BackwardNotImplemented

    layer = _routes().train()
    monkeypatch.setattr(layer, "_weights", lambda x: pytest.fail("producer reached"))
    state = layer.new_state(2, "cpu") if decode else None
    with torch.no_grad(), pytest.raises(BackwardNotImplemented, match="eval"):
        layer(torch.randn(2, 1 if decode else 6, 32, dtype=torch.bfloat16), fsla.LayerContinuation(state))


def test_the_layer_prefill_path_refuses_before_any_kernel_runs(monkeypatch):
    """Eval still checks gradient reachability and the device independently."""
    from fsla.ops.validation import BackwardNotImplemented

    layer = _routes().eval()
    monkeypatch.setattr("fsla.ops.prefill._launch", lambda *args: pytest.fail("prefill launched"))
    with pytest.raises(BackwardNotImplemented, match="has no reverse pass"):
        layer(torch.randn(2, 6, 32, dtype=torch.bfloat16))
    with torch.no_grad(), pytest.raises(NotImplementedError, match="CUDA kernel"):
        layer(torch.randn(2, 6, 32, dtype=torch.bfloat16))


# ---------------------------------------------------------------------------
# The installed layout
# ---------------------------------------------------------------------------


def test_the_prefill_path_imports_from_the_INSTALLED_package_layout():
    """The release blocker this gate exists to close, gated FOREVER.

    **THE DEFECT.** A module under `fsla/` reached a package under `measure/`
    by inserting that directory onto `sys.path` RELATIVE TO ITS OWN FILE. That
    resolves from a source checkout and from nowhere else: the `fsla` wheel packages
    the `fsla/` package alone (`tools/wheels.py`), so an installed wheel has no
    `measure/` sibling and every relocated name raised `ModuleNotFoundError`
    there.

    **WHY A SUBPROCESS OVER A SYNTHESIZED LAYOUT.** `tests/conftest.py` puts
    `measure/` on `sys.path` for the bench packages, so an in-process import
    proves nothing about a wheel. This builds the INSTALLED layout -- a directory
    whose only entry is the `fsla` package -- runs a fresh interpreter with exactly
    that on the path, and imports the whole prefill path there. A regression
    re-introducing a `measure/` reach fails here with the import error itself,
    and one that merely IMPORTS a measure module fails on the second assertion.

    The module list is the prefill path itself -- the facade, the prefill call, the
    state, decode, the page codec -- and nothing else: a module the prefill path does not
    resolve does not belong in a probe about what the prefill path resolves. The
    general `measure/` clause is the release blocker.
    """
    import os
    import pathlib
    import subprocess
    import sys
    import tempfile

    root = pathlib.Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as tmp:
        site = pathlib.Path(tmp)
        # The wheel's shape: `fsla/` and nothing beside it. A symlink rather than a
        # copy so the built extension is the one under test and not a stale duplicate.
        (site / "fsla").symlink_to(root / "fsla", target_is_directory=True)
        assert not (site / "measure").exists()

        probe = (
            "import sys;"
            # Everything the CUDA prefill path resolves, imported by name.
            "import fsla;"
            "from fsla.layer import FSLA;"
            "from fsla.ops.validation import refuse_backward;"
            "from fsla.ops.prefill import prefill;"
            "from fsla.ops.decode import step;"
            "from fsla.state_format import MMA_K_QUANTUM, decode_pages, encode_pages;"
            # Nothing may have come from the checkout's `measure/` or `tests/` tree (by path: the
            # environment itself may sit under a directory of either name, a test's runfiles).
            f"trees = {tuple(str(r / d) for r in {root, pathlib.Path(__file__).parents[2]} for d in ('measure', 'tests'))!r};"
            "bad = [m.__name__ for m in list(sys.modules.values())"
            " if getattr(m, '__file__', None)"
            " and str(m.__file__).startswith(trees)];"
            "print(('BAD' + repr(bad)) if bad else 'CLEAN')")

        env = dict(os.environ)
        env["PYTHONPATH"] = str(site)
        # `-P` (3.11+) keeps the script's directory off `sys.path`, so the checkout
        # cannot leak in through the cwd.
        out = subprocess.run([sys.executable, "-P", "-c", probe],
                             capture_output=True, text=True, cwd=tmp, env=env)

    assert out.returncode == 0, (
        "the prefill path does not import from the installed package layout -- this is "
        f"the ModuleNotFoundError class this gate exists to close.\n{out.stderr}")
    assert out.stdout.strip().endswith("CLEAN"), (
        f"the prefill path pulled in a `measure/` or `tests/` module, which it "
        f"must not: {out.stdout!r}")


def test_the_old_block_major_representation_is_rejected_even_at_identical_byte_count():
    scale = torch.ones(2, 3, 17)
    old = torch.zeros(2, 3, 1, 4, 64, 16, dtype=torch.uint8)
    with pytest.raises(ValueError, match="plane-major"):
        ScaledBlock(data=old, scale=scale, form=quant.ROWS, width=64)


@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 128, 200])
@pytest.mark.parametrize("width", [3, 16, 17, 35, 79, 193, 256])
def test_contiguous_routing_rows_have_only_token_and_digit_padding(tokens, width):
    B, P = 2, 3
    aligned = next(w for w in (16, 32, 64, 128, 256) if w >= width)
    shape = (B, P, -(-tokens // 64) * 64, aligned)
    source = torch.randint(0, 256, (B, tokens, P, width), generator=torch.Generator().manual_seed(tokens),
                           dtype=torch.uint8)
    data = quant.plane_major(source)
    assert data.shape == shape and data.is_contiguous()
    assert torch.equal(data[:, :, :tokens, :width], source.transpose(1, 2))
    assert not data[:, :, tokens:].any() and not data[..., width:].any()
    rows = quant.token_major(data, tokens, width)
    assert rows.is_contiguous() and torch.equal(rows, source)
    past = data.clone()
    past[:, :, tokens:] = 0xAB
    past[..., width:] = 0xCD
    assert torch.equal(quant.token_major(past, tokens, width), rows)
