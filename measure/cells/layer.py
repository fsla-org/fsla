# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""FSLA'S LAYER ON A LAYER CELL: the FSLA layer a central layer cell's routing and gain build, and the fixture its arms
read.

A central layer cell (`fsla_devtools.cells.layer`, kind `layer` of the one form) states its input -- hidden states and
values drawn from a seed -- and how the layer is built to read it, in FSLA's own terms: the routing (the topology, a
write activation a level, a read tuple a read term) and the logit gain the routing projection is scaled by. `routing`
turns the cell's entries into an `fsla.Routing`; `build` makes the fixture.

The synthetic layer uses independent CPU streams for routing, value and output weights.
The input generator and caller's random state are independent of layer construction.
"""
from __future__ import annotations


def routing(cell, *, bias: bool = False):
    """The cell's routing as an `fsla.Routing`: each entry its activation (`softmax`, `entmax<alpha>`, `tied`), and a
    learned projection bias when enabled (reserved: both producer oracles request biased layers)."""
    from fsla_devtools.cells.form import entry

    from fsla import Routing, RoutingTerm, entmax, softmax, tied

    def activation(word):
        op, alpha = entry(word)
        return {"softmax": softmax, "tied": tied}[op]() if alpha is None else entmax(alpha)

    r = cell.routing
    return Routing(widths=r.topology, write=RoutingTerm(tuple(map(activation, r.write))),
                   read=tuple(RoutingTerm(tuple(map(activation, levels))) for levels in r.read), bias=bias)


class Fixture(dict):
    """A fixture whose parts are each built on first read: an arm builds only what its launch reads, and only the arm
    that reads the produced routes asks for them."""

    def __init__(self, parts: dict, **given) -> None:
        super().__init__(**given)
        self._parts = parts

    def __missing__(self, key):
        if key not in self._parts:
            raise KeyError(key)
        value = self[key] = self._parts[key](self)
        return value


def seeded_layer(cell, device, *, bias=False):  #: reserved: both producer oracles exercise routing biases
    """Apply the declared logit gain in timings and producer oracles."""
    import torch
    from fsla_devtools.cells.streams import Stream

    from fsla import FSLA

    # The router is initialized first. Reuse each projection's own logical initialization
    # and padding contract with a fresh stream. No generator state escapes setup.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(Stream.ROUTER.seed(cell.seed))
        layer = FSLA(routing(cell, bias=bias), hidden_size=cell.hidden_size, num_heads=cell.H, d_v=cell.dv)
        for projection, stream in ((layer.v_proj, Stream.VALUE_WEIGHT), (layer.o_proj, Stream.OUTPUT_WEIGHT)):
            torch.default_generator.manual_seed(stream.seed(cell.seed))
            projection.reset_parameters()
    layer.to(device, cell.torch_dtype).eval()
    if cell.gain != 1.0:
        with torch.no_grad():
            layer.route_W.mul_(cell.gain)
    return layer


def _layer(fx):
    layer = seeded_layer(fx["cell"], fx.get("device", "cuda"))
    for param in layer.parameters():
        param.requires_grad_(False)
    return layer


def _drawn(fx):
    from fsla_devtools.cells.layer import realize

    return realize(fx["cell"])


def _routes(fx):
    """The routes the layer's producer makes for the prefill."""
    import torch

    from fsla.ops.produce import produce_prefill

    layer, x = fx["layer"], fx["x"][:, :fx["cell"].tokens]
    with torch.no_grad():
        return produce_prefill(x, layer.routing, layer._weights(x))[0]


#: each part of a layer fixture, built from the parts it reads; the inputs come from the cell's own generator, so the order
#: the parts are built in never moves them
PARTS = {
    "layer": _layer,
    "drawn": _drawn,
    "x": lambda fx: fx["drawn"].x,
    "v": lambda fx: fx["drawn"].v,
    "routes": _routes,
}


def build(cell) -> Fixture:
    """The fixture: the layer the cell builds (`layer`), the cell's inputs (`x`, `v`) and the routes the layer produces
    for its prefill (`routes`), each built when an arm first reads it.

    IT BUILDS NO CALL PLAN. What a subject times is the launch it names, and the packing a particular op seam does for
    it is that subject's own business.
    """
    if cell.kind != "layer":
        raise TypeError(f"{cell.name} is a {cell.kind} cell; a layer is built on a layer cell")
    return Fixture(PARTS, cell=cell)


__all__ = ["PARTS", "Fixture", "build", "routing"]
