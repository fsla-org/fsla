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
where implemented. Use the bare action for the kernel's primary launch throughout development.
Document incomplete work in the kernel guide and keep its outstanding correctness obligations explicit.
Name a variant only for a distinct measurement or validation scope, such as a state-only oracle.
Use the same isolated launch for the canonical timing suite and its climb subset.

## Timing suites on master

Keep the complete canonical suite on master. A kernel may also declare one small, representative
`climb_cells` subset per canonical suite for fast iteration. Explain the important cases it covers in
the declaration. The shared `kernel_time` macro emits `:time_climb` (or `:time_<variant>_climb`)
with the same subject and checks. It rejects out-of-suite cells, duplicates and selections as large
as the canonical suite. Review the selection for coverage of the relevant workloads.

Use the climb to decide what to try next. Run the complete canonical suite before accepting a
performance claim. A maintained sweep or traced breakdown needs a continuing measurement purpose.
Use `_sweep_<axis>` for a parameter sweep and `_breakdown` for separate CUDA traces.

Keep one-off diagnostics in the owning worktree. A local experiment can narrow `climb_cells` or
declare a temporary session. Remove the temporary targets and restore the representative selection
before submitting the branch. Review the submitted diff for experiment-only cells, targets and scripts.

## Good

A new kernel lands with a `kernel_obligations` beside it naming each of its gates.

## Bad

A kernel the derived kernel list carries with no oracle test and no row.

## Why

Blake, 2026-12-17: "is the warpline stamping even a useful thing we use anymore? should we keep it in the kernels if it jsut
increases compile times and ocmpelxity / spills? i think it can stay as a mainmtinaned feature, but requiring adoption for all
checked in code seems to not be how we are iterating well"; and, on the plan to keep it a maintained feature and require it of
no kernel: "sounds fine".
