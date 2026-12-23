# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DESCRIPTOR: one device and one call of a KERNEL as the planner (``csrc/fsla/src/common/plan/``,
docs/specs/interface/descriptors.md) holds them, validated against the kernel's contract before any launch. Each call builds
its own, internally: immutable, hashable, reusable by every call of the same shape on the same device. Python reads no hardware
fact: the device's are the planner's read, the call's are the caller's -- and what a launch takes from them is the
planner's launch function's (:func:`fsla.ops.decode.decode_launch`).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from fsla.ops._ext import device_index, extension, owed_descriptor

__all__ = ["Descriptor", "descriptor"]


@dataclass(frozen=True, slots=True)
class Descriptor:
    """A validated context: ``kernel`` the kernel it is of (``decode``, ``prefill`` or ``produce``),
    ``device`` the CUDA index of its device, ``call`` the call's facts by name and ``words`` every fact as the planner carries
    it (an operator's argument)."""

    kernel: str
    device: int
    call: tuple[tuple[str, int], ...]
    words: tuple[int, ...]

    def __getitem__(self, fact: str) -> int:
        for name, value in self.call:
            if name == fact:
                return value
        raise KeyError(
            f"the {self.kernel} descriptor holds no call fact {fact!r}; its call facts are {[name for name, _ in self.call]}"
        )


@cache
def call_facts(kernel: str) -> tuple[str, ...]:
    """The names of the call facts ``kernel`` states, as the planner's generated definition of it holds them, in its order."""
    return tuple(extension().fsla_call_facts(kernel).split(","))


@cache
def _descriptor(kernel: str, device: int, call: tuple[tuple[str, int], ...], serving: str) -> Descriptor:
    ext = extension()
    names = call_facts(kernel)
    given = dict(call)
    if set(given) != set(names):
        raise TypeError(f"a {kernel} call supplies the facts {list(names)}; this one gives {sorted(given)}")
    values = [given[name] for name in names]
    owed = ext.fsla_owed_kernels(kernel, device, values, serving)
    if owed:
        owed_descriptor(*owed.split(","))
    words = ext.fsla_descriptor(kernel, device, values, serving)
    return Descriptor(
        kernel=kernel, device=device, call=tuple((name, given[name]) for name in names), words=tuple(int(w) for w in words)
    )


def descriptor(*, kernel: str, device=None, serving: str = "", **call) -> Descriptor:
    """THE VALIDATED DESCRIPTOR of a call of ``kernel`` on ``device`` (the current device when ``None``): the device's facts,
    read once by the planner, and the call's (every call fact of the kernel's registry: its extents, its value width and decay,
    each level's ``width_bits_k`` and its walks, which the producer's cached builders (``fsla.ops.produce``) state from a
    declaration). A context outside the kernel's contract is refused here, before any launch, naming the facts; one the
    contract holds as OWED (`descriptors/owed`, each naming the kernels it waits on) is refused as
    :class:`~fsla.ops._ext.KernelNotBuilt` naming each kernel it waits on, unless ``serving`` names the kernel the descriptor
    is for and the owed descriptor does not wait on it: that kernel's call is held by it. An empty ``serving`` is the op's own
    call, which launches every kernel of the op, so any kernel an owed descriptor waits on refuses it."""
    facts = tuple(sorted((name, int(value)) for name, value in call.items()))
    return _descriptor(kernel, device_index(device), facts, serving)


def level_facts(kernel: str, widths: tuple[int, ...]) -> dict[str, int]:
    """The facts a call of ``kernel`` states per level: each width of the ALIGNED topology as its log2 (a power of two from
    16 to 256: the kernels read no other, docs/specs/state/format.md#two-topologies) and ``levels``; a level beyond the
    call's depth is 0. The kernel's own call facts
    name how many levels its contract holds. No fact states a side's walk or density: the prefill's densities are the
    call's own input, and decode ballots its own digits."""
    for level, width in enumerate(widths):
        if width < 1 or width & (width - 1):
            raise ValueError(
                f"level {level + 1}'s width is {width}: a level's width is a power of two (the contract states it as "
                f"width_bits_{level + 1}, its log2)"
            )
    depth = sum(name.startswith("width_bits_") for name in call_facts(kernel))
    facts = {"levels": len(widths)}
    for level in range(depth):
        facts[f"width_bits_{level + 1}"] = widths[level].bit_length() - 1 if level < len(widths) else 0
    return facts


def order_facts(kernel: str, order: tuple[int, ...]) -> dict[str, int]:
    """The state's level order as a call's facts (docs/specs/state/format.md): ``stored_level_k`` the declared
    level (from 1) the state stores at position ``k`` from the outermost, 0 beyond the call's depth -- the runtime field
    a kernel addresses the state's pages through."""
    depth = sum(name.startswith("stored_level_") for name in call_facts(kernel))
    return {f"stored_level_{k + 1}": order[k] + 1 if k < len(order) else 0 for k in range(depth)}


@cache
def _decode_descriptor(topology, d_v: int, read_terms: int, order: tuple[int, ...],
                       batch_heads: int, device: int, stamp: int = 0) -> Descriptor:
    return descriptor(kernel="decode", device=device, stamp=stamp, d_v=d_v, read_terms=read_terms, batch_heads=batch_heads,
                      **level_facts("decode", tuple(topology.widths)), **order_facts("decode", order))


@cache
def _prefill_descriptor(topology, d_v: int, decay: bool, tokens: int, batch_terms: int, stateful: bool, order,
                        device: int, stamp: int, serving: str = "") -> Descriptor:
    return descriptor(
        kernel="prefill",
        device=device,
        serving=serving,
        d_v=d_v,
        decay=int(decay),
        tokens=tokens,
        batch_terms=batch_terms,
        stateful=int(stateful),
        #: the stamp level of the call's kernels: none on every call but a measurement's (docs/specs/measurement/stamps.md)
        stamp=stamp,
        **level_facts("prefill", tuple(topology.widths)),
        **order_facts("prefill", order),
    )
