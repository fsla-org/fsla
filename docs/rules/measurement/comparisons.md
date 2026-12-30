---
id: measurement/comparisons
rule: Compare independently sampled configurations under matching conditions, with both source runs and their validation. Measure both ends at scale on the same grid and report each build's own schedule and counts beside time.
applies-to:
  - "measure/**"
  - "bazel/measurements.bzl"
enforced-by: the session's needs (`bazel/measurements.bzl`); review: the cells compared
guide: docs/guides/measuring.md
---
A cross-system comparison lives in fsla-bench. For `independent/v1`, use a fresh process
for each configuration on each pass. Compare the medians of the worker medians after checking
that every required worker measured the intended workload.
Keep the run ID, member identity, revision, dependencies, device and environment,
clock policy, realized workload and validation evidence for each side. Reuse a result
from another session when these checks establish comparability. A different candidate
commit or run ID alone does not invalidate a reference. Rerun a member when its inputs,
code, dependencies, execution conditions or required evidence change.

Never combine protocols in one comparison. Reserve paired sampling for a separately
specified experiment that needs to resolve a particularly sensitive difference. No current
comparison requires it. Independent samples have no paired-round statistic.

## Controlled parameter sweeps

Keep the random draws fixed wherever the geometry permits. For a logit-gain sweep, use a
single seed for all gains, including the centre. Verify that the
inputs and initial weights agree and that only the routing projection receives the scale.
Identify any independent draws when comparing configurations with different geometry.

## A climb's working decisions

A representative `:time_climb` or `:time_<variant>_climb` session can guide an optimization.
Use the same cells and conditions on both sides. Resolve differences near the run-to-run spread by
repeating both measurements under the same conditions. Acceptance requires the full canonical
suite. Published comparisons also require the matching evidence above. Keep one-off diagnostic
targets in the worktree and remove them before submission.

## Good

A candidate and a validated reference collected independently on matching GPUs have
the same workload and sampling protocol. Both records identify the measured code,
clock policy and workers. The comparison reports the spread and both source IDs.

## Bad

Reporting a speedup against a historical latency with a different protocol or unknown
workload, or treating two unrelated workers as a matched pair.

## Naming timing subjects

Use `<scope>_<operation>_<state>` for layer-derived subjects. Use `op` for the public call over ready operands,
`projected` for the input projections through attention and `layer` for the public forward including output projection.
Prefill takes `stateless`, `retaining` or `continued`. Decode takes `empty` or `populated`. Match prefix length, populated storage and timed updates across implementations.
Record how the state was populated. FSLA runs production prefill. FA4 draws a populated KV cache.
Report ratios within process spread with uncertainty,
and withhold speedups when correctness or coverage is unresolved.
Use `kernel_<name>` for an isolated launch. Reserve `prepared_` for internal multi-launch diagnostics.
The subject prefix, reported level and scope must agree. Match scope and state semantics across systems. Record each implementation’s state provenance separately.
