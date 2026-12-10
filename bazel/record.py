#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE GRAPH LIBRARY'S RECORD AND ITS BUILD RULES, two runs over the same statements (`bazel/defs.bzl`'s `fsla_extension`):

    record.py --out RECORD ...     # `fsla_cu13/_build_config.py` for one build's parameters (`tools/build_record.py`'s writer)
    record.py --rules VERDICT ...  # the rules' verdict, captured: its text, then `exit <status>`; the run itself succeeds

THE RULES: rule 1 (`tools/toolchains.py`'s `rule1`: the graph's ptxas, cuobjdump and nvdisasm are fsla-devtools' toolkit
pin's version texts byte for byte -- the tie between the tools `@cuda_tools` unpacked and the pin that names them -- and the
environment's torch is the toolchain's CUDA major), rule 3 (every architecture is a built one) and rule 5 (the vendored tree
is its pin's). The record states what the build used and is written whatever the rules find; the rules are judged by a
test that reads the verdict (`//:library_checks.build_rules`, bazel/verdicts.py), so the library builds whenever its code
compiles.
Docs: docs/guides/build-graph.md#gates.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

#: unresolved: in the sandbox the script is a link, and its siblings are the action's declared inputs beside it
ROOT = Path(__file__).absolute().parents[1]
sys.path[:0] = [str(ROOT / "bazel"), str(ROOT / "tools"), str(ROOT)]
import arms  # noqa: E402
import build_record  # noqa: E402
import toolchains  # noqa: E402

from hardware import registry  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="write the record")
    mode.add_argument("--rules", type=Path, help="write the rules' verdict, captured")
    ap.add_argument("--pin", type=Path, required=True, help="fsla-devtools' CUDA toolkit pin (pins/cuda_toolkit_pin.json)")
    ap.add_argument("--ptxas", required=True, help="the graph's ptxas")
    ap.add_argument("--cuobjdump", required=True, help="the graph's cuobjdump")
    ap.add_argument("--nvdisasm", required=True, help="the graph's nvdisasm")
    ap.add_argument("--archs", required=True)
    ap.add_argument("--table", action="append", default=[], metavar="FAMILY=PATH", help="a family's generated table")
    ap.add_argument("--contract", default="full", help="the build's contract: `full`, or the narrowed contract it names")
    ap.add_argument(
        "--distributed",
        required=True,
        choices=("True", "False"),
        help="the distributed library (`--//:distributed`): the contract without the internal descriptors, a wheel's",
    )
    ap.add_argument("--decode-eight-warps", required=True, choices=("True", "False"),
                    help="decode's measurement-only switch (`--//:decode_eight_warps`): every decode arm at eight warps")
    ap.add_argument("--torch", required=True, help="the environment's torch version")
    ap.add_argument("--torch-cuda", required=True, help="the CUDA release the environment's torch was built for")
    ap.add_argument("--cxx11-abi", required=True, choices=("True", "False"))
    a = ap.parse_args()

    toolchain = toolchains.load(a.pin)
    archs = [x for x in a.archs.split(",") if x]
    built = registry.built()
    vendored = ROOT / "csrc" / "third_party" / "cutlass"
    if a.rules:
        a.rules.write_text(rules(a, toolchain, archs, built, vendored))
        return 0
    a.out.write_text(build_record.render(build_record.config(
        version=build_record.version(ROOT / "fsla" / "__init__.py"), archs=archs,
        iteration=arms.is_iteration(a.contract, archs, built),
        distributed=a.distributed == "True",
        decode_eight_warps=a.decode_eight_warps == "True",
        toolchain=toolchain.name,
        #: the assembler the build ran, as it names itself: rule 1 holds it to the pin's
        ptxas=toolchains.normalize(toolchains.version_text(a.ptxas)), torch=a.torch, cxx11_abi=a.cxx11_abi == "True",
        cutlass_pin=build_record.vendored_pin(vendored, check=False))))
    return 0


def rules(a, toolchain, archs, built, vendored: Path) -> str:
    """The verdict of rules 1, 3 and 5: the line of each rule that holds, the refusal of each that does not, then
    `exit <status>`."""
    lines, status = [], 0

    def rule1() -> str:
        #: the binary checks' disassemblers are the pin's too
        readers = {"cuobjdump": toolchains.version_text(a.cuobjdump), "nvdisasm": toolchains.version_text(a.nvdisasm)}
        return toolchains.rule1(toolchain, toolchains.version_text(a.ptxas), a.torch_cuda, readers)

    for name, check in (
        ("rule 1", lambda: print(f"rule 1 OK  toolchain {toolchain.name}, torch CUDA {a.torch_cuda}, ptxas: " + rule1())),
        ("rule 3", lambda: build_record.rule3(archs, built)),
        ("rule 5", lambda: build_record.vendored_pin(vendored)),
    ):
        said = io.StringIO()
        try:
            with contextlib.redirect_stdout(said):
                check()
            lines.append(said.getvalue().strip())
        except (RuntimeError, SystemExit, toolchains.ToolchainError) as refused:
            lines.append(f"RED  {name}: {refused}")
            status = 1
    return "\n".join(lines) + f"\nexit {status}\n"


if __name__ == "__main__":
    raise SystemExit(main())
