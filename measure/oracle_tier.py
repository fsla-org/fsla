# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE ORACLE TIER AS AN INSTRUMENT (`//measure:oracle_tier`, recorded by `bazel build --gpu_work
//measure:store_oracle_tier`): what the kernels' oracle batches (`:oracle.batch<i>` of each kernel, fsla-devtools'
`comparison`) recorded, one result file an arm, read on a CPU -- how many arms ran, WHICH ended without an outcome or whose
comparison failed or raised (a stored fact, not a number re-derived by hand; whether the failure was the arm's expected one
is the arm's test's), every per-slot comparison's margins (so the clauses' headroom is on the record) and the worst margin
per slot.

    python measure/oracle_tier.py --json tier.json      # in the instrument's tree (fsla_devtools.instrument)

The batches are the instrument's data: a device action each, built where a platform serves their needs.
`bazel test --gpu_work //... --test_tag_filters=oracle` is the gate; this is the tier's record.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fsla_devtools.results import portable

ROOT = Path(__file__).resolve().parents[1]
RESULTS = "*.result.json"


def arm_failures(arm: str, result: dict) -> list[dict]:
    """The ways an arm's recorded outcome failed: no outcome (its process ended past its timeout or dead), an error where it
    was raised, or a slot whose comparison failed, each with the first line of its message."""
    if result["outcome"] is None:
        return [{"arm": arm, "verdict": "process", "message": json.dumps(result["process"], sort_keys=True)[:300]}]
    out = result["outcome"]
    found = []
    if out["error"] is not None:
        text = f"{out['error']['type']}: {out['error']['message']}"
        found.append({"arm": arm, "verdict": "error", "message": portable(text[:300], ROOT)})
    for slot in out["slots"] or []:
        if slot["message"]:
            found.append({"arm": arm, "verdict": f"slot {slot['slot']}", "message": portable(slot["message"][:300], ROOT)})
    return found


def tier() -> dict:
    files = sorted(ROOT.rglob(RESULTS))
    if not files:
        raise SystemExit("oracle tier: no arm's result file is in the tree")
    failed, rows = [], []
    for path in files:
        result = json.loads(path.read_text())
        arm = f"{path.parent.relative_to(ROOT)}:{result['key']}"
        failed += arm_failures(arm, result)
        for slot in ((result["outcome"] or {}).get("slots") or []):
            rows.append({"arm": arm, "slot": slot["slot"], "worst": slot.get("worst"), "margins": slot.get("margins")})
    worst: dict[str, float] = {}
    for row in rows:
        if row["worst"] is not None:
            worst[row["slot"]] = max(worst.get(row["slot"], 0.0), row["worst"])
    return {"arms": len(files), "failed": failed, "margins": rows, "worst_margin": worst}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path, required=True)
    a = ap.parse_args()
    out = tier()
    a.json.write_text(json.dumps(out, sort_keys=True) + "\n")
    print(f"oracle tier: {out['arms']} arms, {len(out['failed'])} failures recorded, {len(out['margins'])} comparisons")
    return 0


if __name__ == "__main__":
    sys.exit(main())
