---
id: measurement/comparisons
rule: Compare builds for publication in one independent timing session at real clocks, at both ends at scale, on the same grid with the baseline's own schedule and counts beside time. Separate sessions can guide a climb.
applies-to:
  - "measure/**"
  - "bazel/measurements.bzl"
enforced-by: the session's needs (`bazel/measurements.bzl`); review: the cells compared
guide: docs/guides/measuring.md
---
A cross-system comparison lives in fsla-bench. For `independent/v1`, use a fresh process
for each configuration on each pass. Compare the medians of the worker medians after checking
that every required worker measured the intended workload.
Never combine protocols in one comparison.

## Controlled parameter sweeps

Keep the random draws fixed wherever the geometry permits. For a logit-gain sweep, use a
single seed for all gains, including the centre measured in the same session. Verify that the
inputs and initial weights agree and that only the routing projection receives the scale.
Identify any independent draws when comparing configurations with different geometry.

## A climb's working decisions

A representative `:time_climb` or `:time_<variant>_climb` session can guide an optimization.
Use the same cells and conditions on both sides. Resolve differences near the run-to-run spread by
repeating both measurements under the same conditions. Acceptance requires the full canonical
suite. Published comparisons also require the same-card evidence above. Keep one-off diagnostic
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
Prefill takes `stateless`, `retaining` or `continued`. Decode takes `empty` or `populated`. Match prefix length, populated storage and timed updates across implementations.
Record how the state was populated. FSLA runs production prefill. FA4 draws a populated KV cache.
Report ratios within process spread with uncertainty,
and withhold speedups when correctness or coverage is unresolved.
Use `kernel_<name>` for an isolated launch. Reserve `prepared_` for internal multi-launch diagnostics.
The subject prefix, reported level and scope must agree. Match scope and state semantics across systems. Record each implementation’s state provenance separately.
