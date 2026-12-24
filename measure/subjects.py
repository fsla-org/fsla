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
from functools import partial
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

    #: Setup-only references for the provider's fixture accounting and validation. Only call/reset survive setup.
    inputs: tuple = ()
    scratch: tuple = ()
    outputs: tuple = ()
    plane: torch.Tensor | None = None
    snapshot: torch.Tensor | None = None


#: Historical levels stay readable beside the finer scope each member now reports.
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
    #: projections that produce the routing. Scope distinguishes projected calls from complete forward calls.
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
    return Launch(call=run, inputs=(routes, values, masks, density))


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

    def run():
        return fsla.prefill(routes, values, masks, density, state=state)[0]

    launch = _live(run, (routes, values, masks, density), plane, populated=drawn.entry is not None)
    run()
    launch.reset()
    return launch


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
    from fsla.ops.carry import bind_fold, output_planes, plan_workspace, present_masks, scale_products
    from fsla.ops.prefill import PrefillContext, descriptor_of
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
    heads = (routes.batch * routes.term_planes, routes.batch * routes.write_heads)
    workspace = plan_workspace(routes.aligned_topology.widths, present_masks(masks)[2], heads, routes.tokens,
                               values.device)
    launch = bind_fold(routes, values, masks, density, call, num, den, plane if entry is not None else None,
                       plane, workspace=workspace, plan_descriptor=plan, products=products)

    def run():
        if not kernel:
            scale_products(routes, out=products)
        launch()

    def reset():
        if entry is not None:
            plane.copy_(entry)

    run()
    reset()
    return Launch(call=run, reset=reset, inputs=(routes, values, masks, density),
                  scratch=(num, den, workspace, products), plane=plane, snapshot=entry,
                  state_bytes=None if plane is None else _bytes(plane))


def carry_plan(fx) -> Launch:
    """THE CARRY'S PLANNING LAUNCH on this cell's bundle (`fsla.ops.carry_plan.plan_carry`,
    docs/specs/kernels/planning-launch.md), as the carry's call shape hands it -- the batch-heads of each side, the tokens and
    the value width; a shape outside the launch's contract is refused by name."""
    from fsla.ops.carry_plan import bind_plan
    from fsla.ops.prefill import PrefillContext, descriptor_of
    from measure.cells import realize

    spec = fx["cell"]
    routes, values, masks, density = bundle_of(spec, realize(spec))
    heads = [routes.batch * routes.term_planes, routes.batch * routes.write_heads]
    widths = [int(w) for w in routes.aligned_topology.widths]
    call = descriptor_of(PrefillContext(routes=routes, values=values, masks=masks, density=density,
                                        stamp=stamp_level(fx)), serving="carry_plan")

    workspace, run = bind_plan(masks, density, widths, heads, routes.tokens, int(values.shape[-1]), call)
    run()
    #: bind_plan may compact mask views. Report the bound density and packed masks actually retained by its partial.
    return Launch(call=run, inputs=run.args[1:3], outputs=(workspace,))


def intra(fx) -> Launch:
    """THE INTRA on this cell's bundle (`fsla.ops.intra.intra`, docs/specs/kernels/intra.md): every within-window pair
    added into planes made once and zeroed between calls, as the carry's are, so a call is the intra's launch alone; the
    values and the planes at the caller's `d_v` as the op's contract takes them; a form the op does not build is refused
    by name."""
    from fsla.ops.carry import output_planes, scale_products
    from fsla.ops.intra import bind_intra
    from fsla.ops.prefill import PrefillContext, descriptor_of
    from measure.cells import realize

    routes, values, masks, density = bundle_of(fx["cell"], realize(fx["cell"]))
    call = descriptor_of(PrefillContext(routes=routes, values=values, masks=masks, density=density,
                                        stamp=stamp_level(fx)), serving="intra")
    values = values.contiguous()
    num, den = output_planes(routes, values)
    products = scale_products(routes)
    launch = bind_intra(routes, values, num, den, call, products=products)

    def reset():
        num.zero_()
        den.zero_()

    launch()
    reset()
    rows = tuple(block.data for block in (*routes.read, *routes.write))
    return Launch(call=launch, reset=reset, inputs=(rows, products, values), outputs=(num, den))


def readout(fx) -> Launch:
    """The final normalization alone, with fixed joint rows and the output allocated outside the timer."""
    from fsla.ops.carry import output_planes
    from fsla.ops.prefill import PrefillContext, descriptor_of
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
    return Launch(call=launch, inputs=(num, den), outputs=(y,))


# ------------------------------------------------------------------ layer cells

def _compact(x, start: int, count: int) -> torch.Tensor:
    """A contiguous view can still own a long untimed prefix. Keep only the selected tokens."""
    if start == 0 and count == x.shape[1] and x.is_contiguous() and x.nbytes == x.untyped_storage().nbytes():
        return x
    return x[:, start:start + count].clone(memory_format=torch.contiguous_format)


def _live(run, inputs, plane=None, *, populated=False, scratch=()) -> Launch:
    """Snapshot once for an existing history. An empty sequence needs only an in-place clear."""
    if plane is None:
        return Launch(call=run, inputs=inputs)
    snapshot = plane.clone() if populated else None
    reset = plane.zero_ if snapshot is None else lambda: plane.copy_(snapshot)
    return Launch(call=run, reset=reset, inputs=inputs, scratch=scratch, plane=plane, snapshot=snapshot,
                  state_bytes=_bytes(plane))


def _forward(layer, x, state) -> Callable:
    from fsla import LayerContinuation

    continuation = None if state is None else LayerContinuation(state=state)

    def run():
        with torch.no_grad():
            return layer(x, continuation=continuation)[0]

    return run


def _layer_prefill(fx, *, scope: str, retain: bool, continued: bool = False) -> Launch:
    """A whole prompt or continuation. Only the public op takes one precomputed bundle."""
    import fsla

    spec, layer = fx["cell"], fx["layer"]
    prefix = spec.context if continued else 0
    x = _compact(fx["x"], prefix, spec.tokens)
    if retain and x.shape[1] == 1:
        raise ValueError("one token with a state dispatches to decode, not retaining prefill")
    state = layer.new_state(spec.B, x.device) if retain else None
    with torch.no_grad():
        if prefix:
            layer._prefill(fx["x"][:, :prefix].contiguous(), state, output="projected")
        if scope == "op":
            bundle = layer._produce(x)

    if scope == "op":
        def run():
            with torch.no_grad():
                return fsla.prefill(*bundle, state=state)[0]

        inputs = bundle
    elif scope == "projected":
        def run():
            with torch.no_grad():
                return layer._prefill(x, state, output="projected")[0]

        inputs = (x,)
    else:
        run = _forward(layer, x, state)
        inputs = (x,)
    return _live(run, inputs, state._plane if retain else None, populated=continued)


def layer_prefill(fx) -> Launch:
    """All segments and head blocks, from hidden states through attention, before the output map."""
    return _layer_prefill(fx, scope="projected", retain=False)


def layer_prefill_stateful(fx) -> Launch:
    return _layer_prefill(fx, scope="projected", retain=True)


def layer_prefill_continued(fx) -> Launch:
    return _layer_prefill(fx, scope="projected", retain=True, continued=True)


def produce(fx) -> Launch:
    """THE PRODUCER'S ONE LAUNCH on the layer's stretch of tokens (`fsla.ops.produce.launch`): the projection, every level's
    solve and format, the masks, the raw values, the density -- the bundle the op takes, no gradient."""
    spec, layer = fx["cell"], fx["layer"]
    x = _compact(fx["x"], 0, spec.tokens)

    def run():
        with torch.no_grad():
            return layer._produce(x)

    return Launch(call=run, inputs=(x,))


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

    return Launch(call=run, inputs=(token,))


def layer_op(fx) -> Launch:
    return _layer_prefill(fx, scope="op", retain=False)


def _public_decode(routes, values, state) -> Callable:
    import fsla

    def run():
        with torch.no_grad():
            return fsla.decode_step(routes, values, state)[0]

    return run


def decode_public(fx) -> Launch:
    """The public step over the synthetic one-token cell. Retain the sequence so its scratch is reused."""
    from fsla.ops import decode as decode_ops
    from measure.cells.decode import step

    spec = fx["cell"]
    routes, values, state = step(spec, device=fx.get("device", "cuda"))
    _, held, plane = decode_ops.prepare(routes, values, state)
    return _live(_public_decode(routes, values, state), (routes, values), plane,
                 populated=spec.state == "carried", scratch=(held,))


def decode_step(fx) -> Launch:
    """ONE single-token step on a decode cell, from the state the cell states.

    The state's plane is MUTATED by the call, which is what a decode step is, so the launch's reset restores ONLY WHAT A
    CALL CHANGED -- the plane, back to the bytes the cell's state put there (zeroed for a fresh cell) -- and nothing else:
    each timed call is the same step over the same plane at the same addresses. What the step is HANDED is built once,
    here (`measure.cells.decode.step`): the cell's operands, its state, and the sequence's scratch, which its first step
    would otherwise allocate and zero inside the timed call and every later step of a sequence reuses.
    """
    from fsla.ops import decode as decode_ops
    from measure.cells.decode import step

    routes, values, state = step(fx["cell"], device=fx.get("device", "cuda"))
    decode_ops.validate_context(routes, values, state, None)
    descriptor, held, plane = decode_ops.prepare(routes, values, state, stamp=stamp_level(fx))
    launch = decode_ops.build_launch(descriptor, routes, values, plane, held)

    def run():
        with torch.no_grad():
            return decode_ops.step(launch)

    return _live(run, (routes, values), plane, populated=fx["cell"].state == "carried", scratch=(held,))


def _bytes(plane) -> int:
    return plane.numel() * plane.element_size()


def _layer_decode(fx, *, scope: str, populated: bool) -> Launch:
    """One token at the same input offset for all scopes. Production prefill seeds a populated state once."""
    from fsla.ops import decode as decode_ops
    from fsla.ops.produce import produce_decode

    spec, layer = fx["cell"], fx["layer"]
    token = _compact(fx["x"], spec.tokens, 1)
    state = layer.new_state(spec.B, token.device)
    with torch.no_grad():
        if populated:
            layer._prefill(fx["x"][:, :spec.tokens].contiguous(), state, output="projected")
        routes, values = produce_decode(token, layer.routing, layer._weights(token))
    _, held, plane = decode_ops.prepare(routes, values, state)
    if scope == "op":
        run = _public_decode(routes, values, state)
        inputs = (routes, values)
    elif scope == "projected":
        def run():
            with torch.no_grad():
                return layer._decode(token, state, output="projected")

        inputs = (token,)
    else:
        run = _forward(layer, token, state)
        inputs = (token,)
    return _live(run, inputs, plane, populated=populated, scratch=(held,))


def layer_decode(fx) -> Launch:
    """One step on an empty state, through the producer and decode, before the output projection."""
    return _layer_decode(fx, scope="projected", populated=False)


def layer_decode_populated(fx) -> Launch:
    return _layer_decode(fx, scope="projected", populated=True)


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
    #: Layer-derived public ops take ready operands. Projected calls include the input projections and routing.
    #: The full calls invoke public forward, including head assembly and one output projection.
    "layer_prefill": _subject("layer_prefill", layer_prefill, level="layer", stamp="csrc_build_stamp"),
    "layer_prefill_stateful": _subject("layer_prefill_stateful", layer_prefill_stateful, level="layer",
                                       stamp="csrc_build_stamp"),
    "layer_op": _subject("layer_op", layer_op, level="op", stamp="csrc_build_stamp"),
    "decode_step": _subject("decode_step", decode_step, level="op", stamp="csrc_build_stamp", stamps_call=True),
    "decode_public": _subject("decode_public", decode_public, level="op", stamp="csrc_build_stamp"),
    "layer_decode": _subject("layer_decode", layer_decode, level="layer", stamp="csrc_build_stamp"),
    "layer_decode_populated": _subject("layer_decode_populated", layer_decode_populated, level="layer",
                                       stamp="csrc_build_stamp"),
    "layer_prefill_continued": _subject("layer_prefill_continued", layer_prefill_continued, level="layer",
                                        stamp="csrc_build_stamp"),
    "layer_op_stateful": _subject(
        "layer_op_stateful", partial(_layer_prefill, scope="op", retain=True),
        level="op", stamp="csrc_build_stamp"),
    "layer_op_continued": _subject(
        "layer_op_continued", partial(_layer_prefill, scope="op", retain=True, continued=True),
        level="op", stamp="csrc_build_stamp"),
    "forward_prefill": _subject(
        "forward_prefill", partial(_layer_prefill, scope="full", retain=False),
        level="layer", stamp="csrc_build_stamp"),
    "forward_prefill_stateful": _subject(
        "forward_prefill_stateful", partial(_layer_prefill, scope="full", retain=True),
        level="layer", stamp="csrc_build_stamp"),
    "forward_prefill_continued": _subject(
        "forward_prefill_continued", partial(_layer_prefill, scope="full", retain=True, continued=True),
        level="layer", stamp="csrc_build_stamp"),
    "decode_public_populated": _subject(
        "decode_public_populated", partial(_layer_decode, scope="op", populated=True),
        level="op", stamp="csrc_build_stamp"),
    "forward_decode_empty": _subject(
        "forward_decode_empty", partial(_layer_decode, scope="full", populated=False),
        level="layer", stamp="csrc_build_stamp"),
    "forward_decode_populated": _subject(
        "forward_decode_populated", partial(_layer_decode, scope="full", populated=True),
        level="layer", stamp="csrc_build_stamp"),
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
