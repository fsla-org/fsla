"""Focused tests for the routing declaration types: the topology, the tied marker and the packed router layout."""

import json
from dataclasses import FrozenInstanceError

import pytest
import torch

from fsla import Routing, RoutingTerm, entmax, softmax, tied
from fsla.routing import activations
from fsla.routing.projection import RouterLayout, router_logits
from fsla.routing.types import EntmaxActivation, Tied
from fsla.topology import Topology


def _layout(widths, write, read):
    return Routing(widths, RoutingTerm(write, gain=False), tuple(RoutingTerm(t, gain=False) for t in read)).layout()


def test_the_tied_marker_is_a_marker_and_reads_the_write_side():
    assert tied() == Tied() and type(tied()) is Tied
    layout = _layout((4, 8), (entmax(1.5), softmax()), ((tied(), entmax(2.0)),))
    assert layout.read_activation(0, 0) == EntmaxActivation(1.5)
    assert layout.read_activation(0, 1) == EntmaxActivation(2.0)
    assert layout.can_zero("read", 0) and layout.can_zero("write", 0)
    assert layout.can_zero("read", 1) and not layout.can_zero("write", 1)
    #: a tied softmax level is legal and dense on both sides
    dense = _layout((3,), (softmax(),), ((tied(),),))
    assert not dense.can_zero("read", 0) and not dense.can_zero("write", 0)


def test_the_topology_derives_its_shape_and_is_frozen():
    topology = Topology((2, 3, 5, 4))
    assert topology.D == 4 and topology.N == 120
    assert topology.radix_strides == (60, 20, 4, 1)
    assert topology.padded_widths == (16, 16, 16, 16)
    with pytest.raises(FrozenInstanceError):
        topology.widths = ()


def test_the_read_terms_are_the_declared_tuples_and_their_count_is_g():
    one = _layout((4,), (softmax(),), ((entmax(1.5),),))
    assert one.read_terms == 1
    alike = _layout((4,), (softmax(),), ((entmax(1.5),),) * 3)
    assert alike.read_terms == 3 and alike.terms == ((entmax(1.5),),) * 3
    two = _layout((4,), (softmax(),), ((entmax(1.5),), (tied(),)))
    assert two.read_terms == 2
    #: a head that may make zeros on a level makes the level's read side one that may
    assert two.can_zero("read", 0)


@pytest.mark.parametrize(
    "factory,error,match",
    [
        (lambda: EntmaxActivation(True), TypeError, "alpha"),
        (lambda: EntmaxActivation(1), ValueError, "ratified"),
        (lambda: EntmaxActivation(1.8), ValueError, "ratified"),
        (lambda: _layout((4, 4), (softmax(),), ((softmax(), softmax()),)), ValueError, "D=2"),
        (lambda: _layout((4, 4), (softmax(), softmax()), ((softmax(),),)), ValueError,
         "depth D=2"),
        (lambda: _layout((4,), ('softmax',), ((softmax(),),)), TypeError, "registry"),
        (lambda: Topology((0,)), ValueError, ">= 1"),
        (lambda: Topology((257,)), ValueError, "<= 256"),
        (lambda: _layout((4,), (softmax(),), ()), TypeError, "nonempty"),
    ],
)
def test_invalid_topologies_are_rejected_naming_the_reason(factory, error, match):
    with pytest.raises(error, match=match):
        factory()


def test_an_activation_whose_row_is_not_nonnegative_is_refused(monkeypatch):
    """v1's routing is nonnegative and its readout normalized: a registry row that is not is refused at the
    declaration, on either side, by the column and never by a name."""
    monkeypatch.setitem(activations.ACTIVATION_REGISTRY, ("softmax", None),
                        activations.ActivationProperties(exact_zeros=False, nonnegative=False, simplex=False))
    with pytest.raises(ValueError, match="nonnegative"):
        Routing(widths=(4,), write=RoutingTerm((softmax(),)), read=(RoutingTerm((tied(),)),))
    with pytest.raises(ValueError, match="nonnegative"):
        _layout((4,), (entmax(1.5),), ((softmax(),),))


@pytest.mark.parametrize("read_alpha,write_alpha", [(1.5, 1.5), (1.5, 2.0)])
def test_an_untied_sparse_read_over_a_sparse_write_is_declared_as_two_solves(read_alpha, write_alpha):
    untied = Routing(widths=(4,), write=RoutingTerm((entmax(write_alpha),)), read=(RoutingTerm((entmax(read_alpha),)),))
    assert untied.columns() == 4 + 4 + untied.gain_columns and untied.layout().tied_terms(0) == ()
    one = Routing(widths=(4,), write=RoutingTerm((entmax(write_alpha),)), read=(RoutingTerm((tied(),)),))
    assert one.columns() == 4 + one.gain_columns and one.layout().tied_terms(0) == (0,)


def test_the_routing_refuses_its_malformed_declarations_by_name():
    with pytest.raises(TypeError, match="tuple of ints"):
        Routing(widths=[4], write=RoutingTerm((softmax(),)), read=(RoutingTerm((softmax(),)),))
    with pytest.raises(TypeError, match="RoutingTerm"):
        Routing(widths=(4,), write=RoutingTerm((softmax(),)), read=(softmax(),))
    with pytest.raises(ValueError, match=">= 1"):
        Routing(widths=(0,), write=RoutingTerm((softmax(),)), read=(RoutingTerm((softmax(),)),))
    #: any logical width from 1 to 256 (docs/specs/state/format.md#two-topologies): a level of one digit is declared
    assert Routing(widths=(1,), write=RoutingTerm((softmax(),)), read=(RoutingTerm((softmax(),)),)).topology.widths == (1,)
    with pytest.raises(TypeError, match="registry"):
        Routing(widths=(4,), write=RoutingTerm((tied(),)), read=(RoutingTerm((softmax(),)),))
    routing = Routing(widths=(4, 8), write=RoutingTerm((softmax(), softmax())),
                      read=(RoutingTerm((softmax(), softmax())), RoutingTerm((tied(), tied()))))
    assert tuple(term.levels for term in routing.read) == routing.layout().terms
    assert routing.layout().read_terms == routing.read_terms == len(routing.read) == 2


def test_the_packed_layout_is_the_write_levels_then_each_read_terms_untied_levels():
    """``route_W`` carries NO column that is not read: the write levels' columns, in level order, then each read term's
    untied levels' (head 0's, then head 1's), each at its level's width; a tied entry has none."""
    layout = _layout((4, 2, 3), (softmax(),) * 3, ((softmax(), tied(), softmax()), (tied(), softmax(), tied())))
    assert layout.level_offsets == (0, 4, 6, 9)
    assert [layout.write_columns(level) for level in range(3)] == [slice(0, 4), slice(4, 6), slice(6, 9)]
    assert layout.read_columns(0, 0) == slice(9, 13)
    assert layout.read_columns(0, 1) is None
    assert layout.read_columns(0, 2) == slice(13, 16)
    assert layout.read_columns(1, 0) is None
    assert layout.read_columns(1, 1) == slice(16, 18)
    assert layout.read_columns(1, 2) is None
    assert layout.packed_router_width == 18
    assert layout.tied_terms(0) == (1,) and layout.tied_terms(1) == (0,)
    #: one read tuple for every head lays out each head's columns in turn
    assert _layout((4,), (softmax(),), ((softmax(),),) * 3).packed_router_width == 16


def test_only_untied_sparse_read_levels_allocate_mask_storage():
    layout = _layout((4, 2, 3), (entmax(1.5), softmax(), softmax()), ((tied(), entmax(2.0), softmax()),))
    assert [layout.has_read_mask_storage(i) for i in range(3)] == [False, True, False]


def test_the_projection_validates_the_packed_parameter_against_the_layout():
    routing = Routing(widths=(2, 3), write=RoutingTerm((softmax(), softmax()), gain=False),
                      read=(RoutingTerm((softmax(), softmax()), gain=False),))
    layout = routing.layout()
    #: write-0, write-1, read-0, read-1: 2, 3, 2, 3 -- 10 columns, every one consumed
    assert layout.packed_router_width == routing.columns() == 10
    x = torch.randn(1, 3, 5)
    logits, gain = router_logits(x, torch.randn(2, 10, 5), layout, route_bias=torch.randn(2, 10),
                                 projection_dtype=torch.float32)
    assert tuple(logits.shape) == (2, 3, 10) and gain is None
    with pytest.raises(ValueError, match="10 routing"):
        router_logits(x, torch.randn(2, 12, 5), layout, projection_dtype=torch.float32)
    with pytest.raises(ValueError, match="route_bias"):
        router_logits(x, torch.randn(2, 10, 5), layout, route_bias=torch.randn(2, 12), projection_dtype=torch.float32)
    #: ONE BIAS A COLUMN: the bias covers the routing columns alone, and the gain's columns come out unbiased
    layout = RouterLayout(routing.topology, layout.write, layout.terms, (0,))
    route_W, bias = torch.randn(2, 11, 5), torch.randn(2, 10)
    with pytest.raises(ValueError, match="route_bias"):
        router_logits(x, route_W, layout, route_bias=torch.randn(2, 11), projection_dtype=torch.float32)
    _, gain = router_logits(x, route_W, layout, route_bias=bias, projection_dtype=torch.float32)
    _, unbiased = router_logits(x, route_W, layout, projection_dtype=torch.float32)
    assert torch.equal(gain, unbiased)


def test_a_wide_level_is_bounded_without_limiting_total_capacity():
    assert Topology((256,) * 3).N == 256 ** 3


def test_production_routing_width_limit_rejects_at_the_level():
    with pytest.raises(ValueError, match="<= 256"):
        Topology((257,))


def test_routing_json_round_trip():
    routing = Routing((7, 16), RoutingTerm((softmax(), entmax(1.5))),
                      (RoutingTerm((tied(), entmax(2)), gain=False), RoutingTerm((softmax(), tied()))),
                      gain_bias_init=4.0, bias=True)
    payload = json.loads(json.dumps(routing.to_dict()))
    assert payload["read"][0]["levels"][0] == {"type": "tied"}
    assert payload["write"]["gain"] is True
    assert Routing.from_dict(payload) == routing
    del payload["write"]["gain"]
    assert Routing.from_dict(payload) == routing
    payload["read"][0]["levels"][0] = {"type": "FSLA"}
    with pytest.raises(ValueError, match="routing level"):
        Routing.from_dict(payload)
