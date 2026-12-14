"""THE ONE READER OF `KERNELS`: the registry of the kernels this tree ships an implementation of (`bazel/arms.bzl`, a literal
read by AST), and of `CONTRACT_FAMILIES`, the kernel registries each matcher reads. The lint, the measure provider and the
support tables call it, so the registry has one reader and one refusal text."""
from __future__ import annotations

import ast
from pathlib import Path


def _literal(root: Path, name: str):
    for node in ast.parse((root / "bazel" / "arms.bzl").read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit(f"bazel/arms.bzl declares no `{name}`")


def shipped_kernels(root: Path) -> list[str]:
    """The kernels `KERNELS` declares in `<root>/bazel/arms.bzl`, in declared order: those with an implementation built."""
    return list(_literal(root, "KERNELS"))


def contract_families(root: Path) -> dict[str, list[str]]:
    """`CONTRACT_FAMILIES` in `<root>/bazel/arms.bzl`: each family and the kernel registries its matcher reads."""
    return {family: list(kernels) for family, kernels in _literal(root, "CONTRACT_FAMILIES").items()}


def built_kernels(root: Path, kernels) -> set[str]:
    """Those of the registry's `kernels` the build ships: a kernel some matcher reads, every matcher that reads it a shipped
    kernel's."""
    shipped, readers = set(shipped_kernels(root)), contract_families(root)
    return {k for k in kernels
            if any(k in read for read in readers.values())
            and all(family in shipped for family, read in readers.items() if k in read)}
