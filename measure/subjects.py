# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""WHAT is timed: one lean callable per kernel this line carries.

A subject takes a REGISTRY cell, builds everything the launch does not pay for, and
returns a :class:`Launch` whose call issues exactly the launch being priced.
The roster mirrors the oracle roster one for one -- a bench roster that does not match
the correctness roster is a roster with kernels nobody measures -- and it includes the
carry. A subject that is absent from the roster while its kernel exists is the defect the
mirroring exists to catch; a subject whose kernel is unbuilt refuses by name, which is an
honest report rather than a number for something that did not run.

**THREE CELL KINDS, ONE FORM** (fsla-devtools' central cells, `fsla_devtools.cells.form.Cell`). A subject declares which
kind it takes. ``kind="carry"`` is a drawn cell (`fsla_devtools.cells.carry`): amplitudes put directly on the simplex,
with the state the sequence enters with, which is what the carry family's oracle and probe run -- read through
`measure.cells`. ``kind="layer"`` is a layer cell (`fsla_devtools.cells.layer`): an input and the routing and logit gain
its layer is built with (`measure.cells.layer`), from which the amplitudes are PRODUCED -- the only way to price the
producer's own solve or the layer's decoded token. ``kind="decode"`` is a decode cell (`fsla_devtools.cells.decode`): one
step's routing drawn at a stated density on its write heads and read terms, its values and the state it steps from
(`measure.cells.decode`), which is what the decode step's timing entries run on.

**EVERYTHING OUTSIDE THE LAUNCH IS BUILT ONCE, HERE.** The bundle and its descriptor:
all of it happens before the callable is returned, so a timed span wraps the launch and nothing else.
"""
from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class Launch:
    """One thing to time: the zero-argument callable that issues it. `reset`, for a launch that changes what
    its next call reads (a carried state, a decode step), restores ONLY WHAT A CALL CHANGED back to what the first call
    saw -- never a fresh draw, build or allocation of the rest -- and is run untimed between two calls (fsla-devtools'
    timing session, never before the first), so every call does the same work on the same data at the same addresses.
    `outside_allocator`, for a launch that holds device memory torch's caching allocator does not see, returns those bytes
    now."""

    call: Callable[[], object]
    reset: Callable[[], None] | None = None
    outside_allocator: Callable[[], int] | None = None
    #: the bytes of the state the call reads and updates, recorded beside its time (none: a stateless call)
    state_bytes: int | None = None


#: THE LEVELS A SUBJECT MAY PRICE, and what each owes (`Subject.level`). The layer subject is one stateless segment: a
#: call the layer splits into segments carries a state between them, which the prefill refuses until the carry's segment
#: boundary is built. The op-level paths are the prefill, stateless and with its state stored, the carry op with its
#: output clears and planning launch, and decode's step.
LEVELS = ("kernel", "op", "layer")


@dataclass(frozen=True)
class Subject:
    """One registered bench: at which LEVEL it prices, which cell kind it takes, how it builds; what it prices is the
    comment above its roster entry."""

    name: str
    kind: str
    build: Callable[[dict], Launch]
    #: THE LEVEL IT PRICES (Blake, 2026-09-15), recorded with every sample so a reading never crosses two of them:
    #: `kernel` is one family's launches and nothing around them; `op` is everything the op does over bare operands and
    #: a state -- the facts, the storage format, the packing and the kernels -- as `prefill` calls it; `layer` adds the
    #: projections that produce the routing, and is the ONLY level at which this library is compared with another.
    level: str
    #: The device-side stamp entry that proves THIS binary carries the family (a path or
    #: a hash cannot: only a fact the device produces can catch a stale binary).
    stamp: str
    #: whether it takes only a cell with decode steps (a fact of the cell: `decode_steps`)
    decodes: bool = False
    #: Whether an op binds all its launches on the same stamped timeline.
    stamps_call: bool = False
    #: whether it takes only a cell with a context (`context`), a layer cell's prefix, and no other layer subject does
    continues: bool = False

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"subject {self.name!r} prices level {self.level!r}; a subject prices one of {LEVELS}")


def stamp_level(fx) -> int:
    """THE CALL'S STAMP LEVEL (docs/specs/measurement/stamps.md), a kernel subject's descriptor's: 0, none, in a timing entry;
    a stamped session's entry states its own (`fx["stamp_level"]`, bazel/measurements.bzl), which an internal descriptor
    serves."""
    return int(fx.get("stamp_level", 0))


# ------------------------------------------------------------------ carry cells

def prefill_op(fx) -> Launch:
    """THE PREFILL AS THE OP RUNS IT: `fsla.prefill` over the cell's bundle, stateless -- the validation, the
    carry, the intra, the glue between them and the readout. A cell the envelope refuses
    raises its refusing clause at the first call."""
    from fsla import prefill
    from measure.cells import realize

    spec = fx["cell"]
    routes, values, masks, density = bundle_of(spec, realize(spec))

    def run():
        return prefill(routes, values, masks, density)

    run()
    return Launch(call=run)


def prefill_stateful_op(fx) -> Launch:
    """THE PREFILL AS THE OP RUNS IT, WITH THE CELL'S STATE: `fsla.prefill` over the cell's bundle from the state the cell
    binds (`fresh` and `none`: the empty state; `carried`: its drawn entry, `measure.cells.decode.seed`), which the call
    continues in place and leaves holding the final state as a decode reads it. The reset restores the plane to the bytes
    the cell put there, outside the timer, and nothing else; the state's bytes are recorded beside the time."""
    import fsla
    from measure.cells import realize
    from measure.cells.decode import seed

    spec = fx["cell"]
    drawn = realize(spec)
    routes, values, masks, density = bundle_of(spec, drawn)
    state = fsla.dense_state(routes.topology, batch=routes.batch, write_heads=routes.write_heads,
                             d_v=values.shape[-1], device=values.device)
    if drawn.entry is not None:
        seed(state, drawn.entry.to(values.device))
    plane = state._plane
    entry = plane.clone()

    def run():
        return fsla.prefill(routes, values, masks, density, state=state)[0]

    run()
    plane.copy_(entry)
    return Launch(call=run, reset=lambda: plane.copy_(entry), state_bytes=_bytes(plane))


def bundle_of(spec, drawn, tokens: slice = slice(None)):
    """``(routes, values, masks, density)``: the cell's draw over ``tokens`` in the format the kernels read, the
    masks and the density the library's own from the bundle's rows (``fsla.masks_and_density``)."""
    from fsla.routing.factors import RouteFactors
    from fsla.routing.masks import masks_and_density
    from fsla.routing.types import Topology

    topology = Topology.opaque(spec.routing.topology, drawn.read[0].shape[2] // drawn.write[0].shape[2])
    #: the cell's drawn write gain folded into write level 0, as a producer folds its own (docs/specs/interface/operands.md)
    read = [x[:, tokens] for x in drawn.read]
    write = [x[:, tokens] for x in drawn.write]
    write[0] = write[0] * drawn.gain[:, tokens, :, None].float()
    routes = RouteFactors.from_levels(topology, read, write)
    masks, density = masks_and_density(routes)
    values = drawn.v[:, tokens].to(torch.bfloat16)
    return routes, values, masks, density


def carry(fx) -> Launch:
    """The whole carry, alone or with its planning launch: refused by name while its read phase is not built
    (`fsla.ops.carry.carry`), so no record stands for it."""
    from fsla.ops.carry import carry as whole
    from measure.cells import realize

    whole(*bundle_of(fx["cell"], realize(fx["cell"])), None)
    raise AssertionError("the carry's read phase is built: this subject times the call")


def carry_fold(fx) -> Launch:
    """The carry's fold, one launch over a fixed plan, from the entry state restored between calls."""
    return _fold(fx, kernel=True)


def carry_fold_op(fx) -> Launch:
    """The fold's steady-state call: the scale products refreshed, then the planning launch and the dependent fold."""
    return _fold(fx, kernel=False)


def _fold(fx, *, kernel: bool) -> Launch:
    import fsla
    from fsla.engine.prefill_call import PrefillContext, descriptor_of
    from fsla.ops.carry import bind_fold, output_planes, scale_products
    from measure.cells import realize
    from measure.cells.decode import seed

    spec = fx["cell"]
    drawn = realize(spec)
    routes, values, masks, density = bundle_of(spec, drawn)
    values = values.contiguous()
    state, plane, entry = None, None, None
    if spec.state != "none":
        state = fsla.dense_state(routes.topology, batch=routes.batch, write_heads=routes.write_heads,
                                 d_v=values.shape[-1], device=values.device)
        if drawn.entry is not None:
            seed(state, drawn.entry.to(values.device))
        plane = state._plane
        if drawn.entry is not None:
            entry = plane.clone()
    call = descriptor_of(PrefillContext(routes=routes, values=values, masks=masks, density=density, state=state,
                                        stamp=stamp_level(fx)), serving="carry")

    plan = None
    if kernel:
        plan = descriptor_of(PrefillContext(routes=routes, values=values, masks=masks, density=density,
                                            state=state), serving="carry_plan")
    num, den = output_planes(routes, values)
    products = scale_products(routes)
    launch = bind_fold(routes, values, masks, density, call, num, den, plane if entry is not None else None,
                       plane, plan_descriptor=plan, products=products)

    def run():
        if not kernel:
            scale_products(routes, out=products)
        launch()

    def reset():
        if entry is not None:
            plane.copy_(entry)

    run()
    reset()
    return Launch(call=run, reset=reset)


def carry_plan(fx) -> Launch:
    """THE CARRY'S PLANNING LAUNCH on this cell's bundle (`fsla.ops.carry_plan.plan_carry`,
    docs/specs/kernels/planning-launch.md), as the carry's call shape hands it -- the batch-heads of each side, the tokens and
    the value width; a shape outside the launch's contract is refused by name."""
    from fsla.engine.prefill_call import PrefillContext, descriptor_of
    from fsla.ops.carry_plan import bind_plan
    from measure.cells import realize

    spec = fx["cell"]
    routes, values, masks, density = bundle_of(spec, realize(spec))
    heads = [routes.batch * routes.term_planes, routes.batch * routes.write_heads]
    widths = [int(w) for w in routes.aligned_topology.widths]
    call = descriptor_of(PrefillContext(routes=routes, values=values, masks=masks, density=density,
                                        stamp=stamp_level(fx)), serving="carry_plan")

    _, run = bind_plan(masks, density, widths, heads, routes.tokens, int(values.shape[-1]), call)
    run()
    return Launch(call=run)


def intra(fx) -> Launch:
    """THE INTRA on this cell's bundle (`fsla.ops.intra.intra`, docs/specs/kernels/intra.md): every within-window pair
    added into planes made once and zeroed between calls, as the carry's are, so a call is the intra's launch alone; the
    values and the planes at the caller's `d_v` as the op's contract takes them; a form the op does not build is refused
    by name."""
    from fsla.engine.prefill_call import PrefillContext, descriptor_of
    from fsla.ops.carry import output_planes, scale_products
    from fsla.ops.intra import bind_intra
    from measure.cells import realize

    routes, values, masks, density = bundle_of(fx["cell"], realize(fx["cell"]))
    call = descriptor_of(PrefillContext(routes=routes, values=values, masks=masks, density=density,
                                        stamp=stamp_level(fx)), serving="intra")
    values = values.contiguous()
    num, den = output_planes(routes, values)
    launch = bind_intra(routes, values, num, den, call, products=scale_products(routes))

    def reset():
        num.zero_()
        den.zero_()

    launch()
    reset()
    return Launch(call=launch, reset=reset)


def readout(fx) -> Launch:
    """The final normalization alone, with fixed joint rows and the output allocated outside the timer."""
    from fsla.engine.prefill_call import PrefillContext, descriptor_of
    from fsla.ops.carry import output_planes
    from fsla.ops.readout import bind_readout
    from measure.cells import realize

    routes, values, masks, density = bundle_of(fx["cell"], realize(fx["cell"]))
    call = descriptor_of(PrefillContext(routes=routes, values=values, masks=masks, density=density,
                                        stamp=stamp_level(fx)), serving="readout")
    num, den = output_planes(routes, values)
    generator = torch.Generator(device=values.device).manual_seed(fx["cell"].seed)
    num.normal_(generator=generator)
    den.uniform_(generator=generator)
    y = torch.empty_like(values, memory_format=torch.contiguous_format)
    launch = bind_readout(num, den, y, call)
    launch()
    return Launch(call=launch)


# ------------------------------------------------------------------ layer cells

def layer_prefill(fx) -> Launch:
    """THE LAYER'S STATELESS PREFILL, one segment, no state in and none stored (`layer_prefill_stateful` stores its final
    state): the hidden states to the op's output -- the producer (every projection in) and the op. The output projection
    is the same GEMM as attention's and is outside both entries."""
    spec, layer = fx["cell"], fx["layer"]
    x = fx["x"][:, :spec.tokens].contiguous()

    def run():
        with torch.no_grad():
            return layer._prefill(x, None, None)[0]

    return Launch(call=run)


def layer_prefill_stateful(fx) -> Launch:
    """THE LAYER'S PREFILL WITH ITS FINAL STATE STORED, one segment: the same producer and op as `layer_prefill`, from a
    fresh zero state (`FSLA.new_state`, made once) that the call leaves holding the sequence's state as a decode reads it.
    The call updates the plane in place, so the reset zeroes it again, outside the timer, and nothing else: every call is
    the same prefill from the same empty state at the same addresses. The state's bytes are recorded beside the time."""
    spec, layer = fx["cell"], fx["layer"]
    x = fx["x"][:, :spec.tokens].contiguous()
    state = layer.new_state(spec.B, x.device)
    plane = state._plane

    def run():
        with torch.no_grad():
            return layer._prefill(x, state, None)[0]

    return Launch(call=run, reset=plane.zero_, state_bytes=_bytes(plane))


def produce(fx) -> Launch:
    """THE PRODUCER'S ONE LAUNCH on the layer's stretch of tokens (`fsla.ops.produce.launch`): the projection, every level's
    solve and format, the masks, the raw values, the density -- the bundle the op takes, no gradient."""
    spec, layer = fx["cell"], fx["layer"]
    x = fx["x"][:, :spec.tokens].contiguous()

    def run():
        with torch.no_grad():
            return layer._produce(x)

    return Launch(call=run)


def produce_decode(fx) -> Launch:
    """THE PRODUCER'S DECODE CALL on the layer cell's first token a sequence (`fsla.ops.produce.launch` in its
    descriptor's decode mode, as `produce_decode` makes it): the projection, every level's solve and format and the raw
    values, no mask and no density. A stamped session's entry states the call's stamp level."""
    from fsla.ops.produce import launch

    layer = fx["layer"]
    token = fx["x"][:, :1].clone(memory_format=torch.contiguous_format)
    level = stamp_level(fx)

    def run():
        with torch.no_grad():
            return launch(token, layer.routing, layer._weights(token), decode=True, stamp=level)

    return Launch(call=run)


def layer_op(fx) -> Launch:
    """THE OP ALONE on the layer's own bundle (the producer run once, untimed): `fsla.prefill`, stateless --
    the carry, the intra, the glue and the readout. Beside `layer_prefill` it splits the
    layer into the producer and the op; beside the stage subjects, the op into its launches and its glue."""
    from fsla import prefill

    spec, layer = fx["cell"], fx["layer"]
    with torch.no_grad():
        routes, values, masks, density = layer._produce(fx["x"][:, :spec.tokens].contiguous())

    def run():
        return prefill(routes, values, masks, density)[0]

    run()
    return Launch(call=run)


def _decode_seed(routes, values, state):
    """A DECODE STATE MADE READY ONCE, by the decode step's own `prepare` (`fsla.engine.decode_step`), as its first step would
    make it: the sequence's scratch held, so every timed step finds it, and the plane the step updates in place, which the
    reset zeroes."""
    from fsla.engine.decode_step import prepare

    return prepare(routes, values, state)[2]


def decode_step(fx) -> Launch:
    """ONE single-token step on a decode cell, from the state the cell states.

    The state's plane is MUTATED by the call, which is what a decode step is, so the launch's reset restores ONLY WHAT A
    CALL CHANGED -- the plane, back to the bytes the cell's state put there (zeroed for a fresh cell) -- and nothing else:
    each timed call is the same step over the same plane at the same addresses. What the step is HANDED is built once,
    here (`measure.cells.decode.step`): the cell's operands, its state, and the sequence's scratch, which its first step
    would otherwise allocate and zero inside the timed call and every later step of a sequence reuses.
    """
    from fsla.engine import decode_step as engine
    from measure.cells.decode import step

    routes, values, state = step(fx["cell"], device=fx.get("device", "cuda"))
    engine.validate_context(routes, values, state, None)
    descriptor, held, plane = engine.prepare(routes, values, state, stamp=stamp_level(fx))
    launch = engine.build_launch(descriptor, routes, values, plane, held)
    entry = plane.clone()

    def run():
        with torch.no_grad():
            return engine.step(launch)

    return Launch(call=run, reset=lambda: plane.copy_(entry), state_bytes=_bytes(plane))


def _bytes(plane) -> int:
    return plane.numel() * plane.element_size()


def layer_decode(fx) -> Launch:
    """THE LAYER'S DECODED TOKEN, one step on a state made once: the token's hidden state to the op's output as
    the layer decodes it (`FSLA._decode`: the producer's launch, its envelope, the decode step); the output projection
    is the same GEMM as attention's and is outside both entries. The state's plane is mutated by the call, so the reset
    restores only it, zeroed as it was seeded; the state and its per-sequence scratch are made once, by the step's own
    preparation. The state is EMPTY at each call: the layer decodes a token it has no context for; the layer's decode from a
    populated state is `layer_decode_populated`."""
    from fsla.ops.produce import produce_decode

    spec, layer = fx["cell"], fx["layer"]
    token = fx["x"][:, spec.tokens:spec.tokens + 1].clone(memory_format=torch.contiguous_format)
    with torch.no_grad():
        routes, values = produce_decode(token, layer.routing, layer._weights(token))
    state = layer.new_state(spec.B, token.device)
    plane = _decode_seed(routes, values, state)

    def run():
        with torch.no_grad():
            return layer._decode(token, state)

    return Launch(call=run, reset=plane.zero_, state_bytes=_bytes(plane))


def layer_decode_populated(fx) -> Launch:
    """THE LAYER'S DECODED TOKEN FROM A POPULATED STATE: the state the layer's own prefill of the cell's `tokens` leaves
    (`FSLA._prefill`, made once and untimed), the decoded token the cell's next one. Each call's decode updates the plane in
    place, so the reset puts back the bytes the prefill left, and nothing else: every call is the same step over the same
    populated state at the same addresses. The state's size is the routing's and not the context's, so it is recorded beside
    the time."""
    from fsla.ops.produce import produce_decode

    spec, layer = fx["cell"], fx["layer"]
    token = fx["x"][:, spec.tokens:spec.tokens + 1].clone(memory_format=torch.contiguous_format)
    state = layer.new_state(spec.B, token.device)
    with torch.no_grad():
        layer._prefill(fx["x"][:, :spec.tokens].contiguous(), state, None)
        routes, values = produce_decode(token, layer.routing, layer._weights(token))
    plane = _decode_seed(routes, values, state)
    entry = plane.clone()

    def run():
        with torch.no_grad():
            return layer._decode(token, state)

    return Launch(call=run, reset=lambda: plane.copy_(entry), state_bytes=_bytes(plane))


def layer_prefill_continued(fx) -> Launch:
    """THE LAYER'S PREFILL FROM A POPULATED STATE: the cell's `tokens` new tokens after the state the layer's own prefill of
    its `context` tokens leaves (`FSLA._prefill`, made once and untimed). The call advances the state's plane in place, so the
    reset puts back the bytes the context's prefill left, and nothing else. Like `layer_prefill` it is the producer and the
    op, the output projection outside; the state's bytes are recorded beside the time."""
    spec, layer = fx["cell"], fx["layer"]
    x = fx["x"]
    new = x[:, spec.context:spec.context + spec.tokens].clone(memory_format=torch.contiguous_format)
    state = layer.new_state(spec.B, x.device)
    with torch.no_grad():
        layer._prefill(x[:, :spec.context].contiguous(), state, None)
    plane = state._plane
    entry = plane.clone()

    def run():
        with torch.no_grad():
            return layer._prefill(new, state, None)[0]

    return Launch(call=run, reset=lambda: plane.copy_(entry), state_bytes=_bytes(plane))


def _roster() -> dict[str, tuple[str, bool, bool]]:
    """Each subject's cell kind, whether it takes only a cell with decode steps and whether only a cell with a context:
    `SUBJECTS` in `measure/entries.bzl`, the one roster (a literal read by AST), which the timing entries are declared over."""
    macros = Path(__file__).resolve().with_name("entries.bzl")
    for node in ast.parse(macros.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "SUBJECTS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit(f"{macros} declares no `SUBJECTS`")


_ROSTER = _roster()


def _subject(name: str, build: Callable[[dict], Launch], level: str, stamp: str, *, stamps_call=False) -> Subject:
    """The roster's subject `name`: its kind and decodes from the roster, the rest from here."""
    kind, decodes, continues = _ROSTER[name]
    return Subject(name, kind, build, level=level, stamp=stamp, decodes=decodes, continues=continues,
                   stamps_call=stamps_call)


#: THE ROSTER: one entry per kernel this line carries, and the op's and the layer's paths over them; a call of a form no
#: kernel builds refuses by name.
SUBJECTS = {
    #: the stateless prefill as `prefill` runs it: carry, intra, glue and readout
    "prefill": _subject("prefill", prefill_op, level="op", stamp="csrc_build_stamp"),
    #: the prefill from the state its cell binds, leaving the final state stored, beside `prefill`'s stateless call
    "prefill_stateful": _subject("prefill_stateful", prefill_stateful_op, level="op", stamp="csrc_build_stamp"),
    #: the whole carry and its op, each refused by name until its read phase is built
    "carry": _subject("carry", carry, level="kernel", stamp="csrc_build_stamp"),
    "carry_op": _subject("carry_op", carry, level="op", stamp="csrc_build_stamp", stamps_call=True),
    #: the carry's fold from the state its cell binds, alone and with its planning launch
    "carry_fold": _subject("carry_fold", carry_fold, level="kernel", stamp="csrc_build_stamp"),
    "carry_fold_op": _subject("carry_fold_op", carry_fold_op, level="op", stamp="csrc_build_stamp", stamps_call=True),
    #: the carry's planning launch
    "carry_plan": _subject("carry_plan", carry_plan, level="kernel", stamp="csrc_build_stamp"),
    #: the intra: every within-window pair added into zeroed planes
    "intra": _subject("intra", intra, level="kernel", stamp="csrc_build_stamp"),
    "readout": _subject("readout", readout, level="kernel", stamp="csrc_build_stamp"),
    #: the producer's one launch: the projection, the solves, the format, the masks and the values
    "produce": _subject("produce", produce, level="kernel", stamp="csrc_build_stamp"),
    #: the producer's decode call on the cell's first token a sequence
    "produce_decode": _subject("produce_decode", produce_decode, level="kernel", stamp="csrc_build_stamp"),
    #: the layer's stateless prefill, one segment: the producer and the op, the output projection outside it as it is
    #: outside attention's
    "layer_prefill": _subject("layer_prefill", layer_prefill, level="layer", stamp="csrc_build_stamp"),
    #: the op alone on the layer's own bundle: den, carry, intra, glue and readout
    #: the layer's prefill from a fresh state that it leaves holding the final state, beside `layer_prefill`'s stateless call
    "layer_prefill_stateful": _subject("layer_prefill_stateful", layer_prefill_stateful, level="layer",
                                       stamp="csrc_build_stamp"),
    "layer_op": _subject("layer_op", layer_op, level="op", stamp="csrc_build_stamp"),
    #: one single-token step on a decode cell through the engine over the dense plane, as the op runs it
    "decode_step": _subject("decode_step", decode_step, level="op", stamp="csrc_build_stamp", stamps_call=True),
    #: the layer's decoded token, the output projection outside it as it is outside attention's: the producer and the
    #: decode step, the layer level a comparison with attention's decode is made at
    "layer_decode": _subject("layer_decode", layer_decode, level="layer", stamp="csrc_build_stamp"),
    #: the layer's decoded token from the state its own prefill of the cell's tokens leaves: the entry a decode against a
    #: populated prefix is read from, beside `layer_decode`'s empty state
    "layer_decode_populated": _subject("layer_decode_populated", layer_decode_populated, level="layer",
                                       stamp="csrc_build_stamp"),
    #: the layer's prefill of the cell's tokens after the state its own prefill of the cell's context leaves
    "layer_prefill_continued": _subject("layer_prefill_continued", layer_prefill_continued, level="layer",
                                        stamp="csrc_build_stamp"),
}


def _intra_reads(widths, d_v) -> bool:
    from fsla.ops import intra as intra_ops

    return intra_ops.reads(widths, d_v)


def applicable(spec) -> list[str]:
    """Which subjects a cell can carry, by the cell's own FACTS: its kind, its backing, and each subject's own
    condition (its decode steps, its widths). A limit of a kernel is the kernel's to refuse, by name, when it is called: none
    is restated here."""
    out = []
    for name, subject in SUBJECTS.items():
        if subject.kind != spec.kind:
            continue
        if subject.decodes and spec.decode_steps == 0:
            continue
        if subject.kind == "layer" and (spec.context > 0) != subject.continues:
            continue
        #: the state is the dense state alone (docs/specs/interface/op.md): a paged backing has no constructor
        if spec.backing != "dense":
            continue
        #: the intra runs at widths it reads, at the stored width the call pads the values to (any length: a partial last
        #: window has its own arms)
        if name in ("prefill", "prefill_stateful") and not _intra_reads(spec.routing.topology, spec.dv):
            continue
        out.append(name)
    return out
