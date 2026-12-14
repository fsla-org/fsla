---
id: kernels/checklist
rule: Every kernel holds every obligation -- oracle test, sanitizer, stamped run, its `:check`, floor, timing entry -- or its `kernel_obligations` says why not.
applies-to:
  - "csrc/fsla/src/**"
  - "csrc/fsla/src/**/BUILD.bazel"
enforced-by: //:ratchet_coverage (a row a kernel, each pointer resolves -- its `manifest` its package's `:check`, a `kernel_checks` beside it --, an `owed` whose artifact exists is refused; the timing entry is `time`, `phases` and `stored`)
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

The kernel list is derived from the source, never written; no kernel is privileged.

## Good

A new kernel lands with a `kernel_obligations` beside it naming each of its gates.

## Bad

A kernel the derived kernel list carries with no oracle test and no row.
