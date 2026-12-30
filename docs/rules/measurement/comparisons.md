---
id: measurement/comparisons
rule: A published or paper-grade comparison of two builds is one interleaved session at real clocks, at both ends at scale, on the same grid with the baseline's own schedule and counts beside time; a climb's working decisions may compare separate sessions' times.
applies-to:
  - "measure/**"
  - "bazel/measurements.bzl"
enforced-by: the session's needs (`bazel/measurements.bzl`); review: the cells compared
guide: docs/guides/measuring.md
---
A cross-system comparison lives in fsla-bench.

## Controlled parameter sweeps

Keep the random draws fixed wherever the geometry permits. For a logit-gain sweep, use a
single seed for all gains, including the centre measured in the same session. Verify that the
inputs and initial weights agree and that only the routing projection receives the scale.
Identify any independent draws when comparing configurations with different geometry.

## A climb's working decisions

A representative `:time_climb` or `:time_<variant>_climb` session can guide an optimization.
Use the same cells and conditions on both sides. Resolve differences near the run-to-run spread by
repeating both measurements or using one interleaved session. Acceptance requires the full canonical
suite. Published comparisons also require the interleaved evidence above. Keep one-off diagnostic
targets in the worktree and remove them before submission.

Blake (2026-12-08), on two times from two sessions on two boxes: "this is generally fine IMO, but for paper-grade results we
cant do it".

## Good

A stored or published comparison: both commits as bundles of one session, the sparse and the dense cell at scale, counts read
beside time. In a climb: a step kept because its `:time` fell 6% against the step before, the two re-timed when a later
change's time contradicted them.

## Bad

Two times from two sessions on different days reported as a speedup.

## Naming timing subjects

Use `<scope>_<operation>_<state>` for layer-derived subjects. Use `op` for the public call over ready operands,
`projected` for the input projections through attention and `layer` for the public forward including output projection.
Prefill takes `stateless`, `retaining` or `continued`. Decode takes `empty` or `populated`. A populated decode consumes
a production prefix. Identify synthetic controls explicitly and record their state source in the cell.
Use `kernel_<name>` for an isolated launch. Reserve `prepared_` for internal multi-launch diagnostics.
The subject prefix, reported level and scope must agree. A comparison must match scope and state provenance.
