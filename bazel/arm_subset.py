#!/usr/bin/env python3
# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE DISTRIBUTED LIBRARY'S ARMS of a family: the arms its rows name, out of the directories the tree's own library compiled
(bazel/cuda.bzl's `arm_subset`, docs/guides/build-graph.md#arms). An arm is compiled once, for every descriptor's rows; the
distributed library links the files of the arms its own rows (the distributed descriptors') reach, under the names the tree's
library gave them (`<family>_arm_<index among all the rows>`), and no other.

    arm_subset.py --all-rows ALL.json --rows ROWS.json --family NAME --directory IN=OUT [--directory IN=OUT ...]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def kept(all_rows: list[list[int]], rows: list[list[int]], family: str) -> list[str]:
    """The stems (`<family>_arm_<index>`) of the arms `rows` names, each by its index among `all_rows`; a row of `rows` that is
    none of `all_rows` is refused, for the distributed descriptors' arms are a part of every descriptor's."""
    index = {tuple(row): i for i, row in enumerate(all_rows)}
    missing = [row for row in rows if tuple(row) not in index]
    if missing:
        raise SystemExit(f"arm_subset: the {family} rows {missing} are none of the arms compiled for every descriptor: the "
                         f"distributed descriptors reach an arm the tree's own contract does not")
    return [f"{family}_arm_{index[tuple(row)]}" for row in rows]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all-rows", required=True, type=Path)
    ap.add_argument("--rows", required=True, type=Path)
    ap.add_argument("--family", required=True)
    ap.add_argument("--directory", action="append", default=[], help="IN=OUT: every arm's files, and where its part goes")
    a = ap.parse_args()
    stems = set(kept(json.loads(a.all_rows.read_text())["arms"], json.loads(a.rows.read_text())["arms"], a.family))
    for pair in a.directory:
        held, out = (Path(p) for p in pair.split("=", 1))
        out.mkdir(parents=True, exist_ok=True)
        found = set()
        for f in sorted(held.iterdir()):
            stem = f.name.split(".", 1)[0]
            if stem in stems:
                shutil.copyfile(f, out / f.name)
                found.add(stem)
        if found != stems:
            raise SystemExit(f"arm_subset: {held} holds no file of {sorted(stems - found)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
