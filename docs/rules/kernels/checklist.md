---
id: kernels/checklist
rule: Every kernel holds every obligation -- oracle test, sanitizer, its `:check`, floor, timing entry -- or its `kernel_obligations` says why not.
applies-to:
  - "csrc/fsla/src/**"
  - "csrc/fsla/src/**/BUILD.bazel"
enforced-by: //:ratchet_coverage (a row a kernel, no stamped run required, each pointer resolves -- its `manifest` its package's `:check`, a `kernel_checks` beside it --, an `owed` whose artifact exists is refused; the timing entry is `time`, `phases` and `stored`)
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

The kernel list is derived from the source, never written; no kernel is privileged.

A stamped run (a stamped arm of the kernel in the tree's own library, [`measurement/stamps.md`](../../specs/measurement/stamps.md)) is no obligation: a kernel that has one MAY declare it (`stamps` of its `kernel_obligations`, a pointer at `//:library`), and a kernel without one declares nothing for it.

## Local Bazel names

Use `<action>[_<variant>][_<subset>]` inside a kernel package. The package identifies the family.
Use `check`, `lint`, `oracle`, `sanitize`, `time`, `inspect` and `floor` for the corresponding obligations
where implemented. Reserve the bare name for the complete operation. A partial implementation names
its variant consistently across timing, inspection and validation, as in `time_fold`, `inspect_fold` and
`oracle_fold`. A prepared multi-launch sequence adds `_prepared` to the timing name.

Use `_climb` for the smaller development set, `_sparse` or `_dense` for a routing subset and
`_sweep_<axis>` for a parameter sweep. Use `_breakdown` for a session with separate CUDA traces.
Declare these sessions with `kernel_time`. The shared macros check names during package loading.
Each timing session exposes `.<cell>` for individual results and `.store` for publication.

## Good

A new kernel lands with a `kernel_obligations` beside it naming each of its gates.

## Bad

A kernel the derived kernel list carries with no oracle test and no row.

## Why

Blake, 2026-12-17: "is the warpline stamping even a useful thing we use anymore? should we keep it in the kernels if it jsut
increases compile times and ocmpelxity / spills? i think it can stay as a mainmtinaned feature, but requiring adoption for all
checked in code seems to not be how we are iterating well"; and, on the plan to keep it a maintained feature and require it of
no kernel: "sounds fine".
