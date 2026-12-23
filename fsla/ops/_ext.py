# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0

"""Lazy loading of the matching CUDA plugin and coordinated trace passes."""
from __future__ import annotations

import importlib
from functools import lru_cache

from fsla import __version__

#: THE BINARY PLUGIN (wheel naming D, docs/guides/building.md#wheels): `fsla` is pure Python and the build of each toolchain is
#: its own distribution, `fsla-cu13`, whose package holds the extension and its build record. A
#: checkout's in-place build lays out the same package, so an installed wheel and a checkout take this one import.
PLUGIN, EXTRA = "fsla_cu13", "cu13"


def _load():
    """The extension module and None, or None and why not. The plugin's build record is read BEFORE its library
    loads: a binary built for another `fsla` never registers its operators in this process."""
    try:
        built = importlib.import_module(f"{PLUGIN}._build_config").BUILD_CONFIG
    except ImportError as e:
        return None, f"no `{PLUGIN}` binary plugin is installed ({e})"
    if built["version"] != __version__:
        return None, (f"`{PLUGIN}` {built['version']} is not this `fsla` ({__version__}); the two are one version, "
                      f"installed together")
    try:
        return importlib.import_module(f"{PLUGIN}._C"), None  # loading the library registers torch.ops.fsla
    except ImportError as e:
        return None, f"`{PLUGIN}`'s extension did not load ({e})"


@lru_cache(maxsize=1)
def _loaded():
    """Resolve the CUDA plugin on first use. Host-only callers need no installed plugin."""
    # Load libtorch and libc10 before the dynamic linker resolves the plugin's dependencies.
    import torch

    module, why = _load()
    if module is None:
        return None, why
    return torch.ops.fsla, None


_MISSING = """\
No FSLA kernel can run: {why}.

Install the binary for your CUDA toolchain at this version:

    pip install "fsla[{extra}]=={version}"

It carries the kernels for every built architecture. A checkout builds
the same package in place (`bazel run //:library`, docs/guides/building.md), and refuses an architecture that
is not built (docs/guides/bringup.md).

There is no CPU or pure-torch fallback by design: `fsla.oracle.naive.naive_fsla` is a float64 reference for checking the
kernel, not a substitute for it.\
"""


def extension():
    """Return the compiled extension module, or raise with an actionable message."""
    ops, why = _loaded()
    if ops is None:
        raise ImportError(_MISSING.format(why=why, extra=EXTRA, version=__version__))
    return ops


def is_available() -> bool:
    """True when the compiled extension imported successfully.

    For probing (tests, capability reporting). Never branch the math on this —
    see the module docstring on why there is no fallback path.
    """
    return _loaded()[0] is not None


def device_index(device) -> int:
    """Resolve the CUDA device or reject an unsupported operand before loading the plugin."""
    import torch

    if isinstance(device, int):
        return device
    if device is not None:
        device = torch.device(device)
        if device.type != "cuda":
            raise NotImplementedError(f"the operands are on {device}; the arm is a CUDA kernel")
    index = None if device is None else device.index
    return torch.cuda.current_device() if index is None else index


def call_passes(descriptor, launch):
    """Run a prepared call once, or bind its stamped sites before playing all its launches.

    Only the outermost traced call owns the passes. Nested calls run in the current pass.
    See docs/specs/measurement/stamps.md#bound-before-the-first-launch.
    """
    if not descriptor["stamp"]:
        return launch()
    ops = extension()
    if not ops.fsla_trace_hold():
        return launch()
    try:
        launch()
        ops.fsla_trace_play()
        result = launch()
        ops.fsla_trace_done()
        return result
    except BaseException as error:
        try:
            ops.fsla_trace_reset()
        except BaseException as cleanup:
            raise error from cleanup
        raise


class KernelNotBuilt(NotImplementedError):
    """An op this line has no kernel for, or a call a kernel does not serve yet (:func:`owed_descriptor`): its fp64 definition
    stands (`fsla.oracle.naive`), its launch raises this."""


def owed_descriptor(*kernels: str):
    """Raise :class:`KernelNotBuilt` for a call inside an OWED descriptor (`hardware/kernels/<op>/descriptors/owed`), naming
    each of ``kernels``, the kernels the descriptor waits on: the contract holds the call and those kernels do not serve it
    yet, whether a waited kernel is built or not."""
    names = " and ".join(kernels)
    raise KernelNotBuilt(
        f"the call lies inside a descriptor owed to the {names} {'kernel' if len(kernels) == 1 else 'kernels'}: "
        f"the contract holds it and {'that kernel does' if len(kernels) == 1 else 'those kernels do'} not serve it yet, "
        "so a call that launches it is refused before any launch. "
        "The op's fp64 definition is fsla.oracle.naive.naive_fsla."
    )


__all__ = ["KernelNotBuilt", "call_passes", "device_index", "extension", "is_available", "owed_descriptor"]
