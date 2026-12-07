# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE SEAM TO WARPLINE: warpline's checker (`warpline.checker`) as this tree's tools call it, in one place, so the model, the
rules and the readers are loaded once and one way. warpline reads and checks the SASS and the profiler's exports (and groups a
profile into a kernel's regions); what is fsla's is which code is which phase (the kernel's regions file) and the budgets. The
production SASS gate is warpline's own check in the graph (bazel/private/extension.bzl's `_sass_gate`); the judgment here
is the one it makes, the manifest of the kernels compared with the declarations (`warpline.declare.compare`), on the same
notice ledger and the same notes (`bazel/checker_guidance.json`).

    checker()                       the checker's modules, imported from the directory `dev_config.warpline_python()` names, or
                                    the one the graph hands in (`FSLA_WARPLINE_PYTHON`)
    inline_listing(cubin)           `nvdisasm --print-line-info-inline` of a cubin, on the graph's toolkit
    PERMIT                          the allowance of a permit: a signature a probe keeps on purpose, whatever its count

-- see docs/guides/ptxas-signatures.md"""
from __future__ import annotations

import functools
import os
import sys
from pathlib import Path
from types import SimpleNamespace


def _dev_config():
    """The dev config, loaded where a lookup needs it: an action handed the directory (`FSLA_WARPLINE_PYTHON`) needs none."""
    import dev_config

    return dev_config


@functools.cache
def checker() -> SimpleNamespace:
    """warpline's checker modules, imported where first needed: the package's directory is handed in (a `checker_run` target
    such as `bazel run //tools:sass_bodies`, a test tier)."""
    root = os.environ.get("FSLA_WARPLINE_PYTHON") or _dev_config().warpline_python()
    if root is None:
        raise SystemExit("the checker is warpline's, which the graph hands the tool: bazel run //tools:<tool> -- ...")
    if root not in sys.path:
        sys.path.insert(0, root)
    from warpline import checkers, declare
    from warpline import manifest as formats
    from warpline.checker import flow, manifest, model, ncu, readers, rules, runner
    from warpline.checker import notices as ledgers
    from warpline.checker.rules import _steps as steps

    return SimpleNamespace(
        checkers=checkers,
        declare=declare,
        formats=formats,
        flow=flow,
        manifest=manifest,
        model=model,
        ncu=ncu,
        readers=readers,
        rules=rules,
        runner=runner,
        ledgers=ledgers,
        steps=steps,
        root=Path(root),
    )


def inline_listing(cubin_path: Path) -> str:
    """`nvdisasm --print-line-info-inline` of a cubin, by the graph's toolkit (`runner.inline_listing`)."""
    return checker().runner.inline_listing(Path(cubin_path), _dev_config().cuda_home())


#: what a declaration of a PERMIT allows: the signature a probe means to keep, whatever its count (no bound)
PERMIT = 10**9

