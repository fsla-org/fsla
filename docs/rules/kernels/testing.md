---
id: kernels/testing
rule: Each kernel has unit, integration and oracle tests, its oracle arms draw the corners, a sanitizer row on its one-CTA cells, and runs first under a kill timeout.
applies-to:
  - "csrc/fsla/src/**"
  - "tests/**"
enforced-by: //:ratchet_coverage (the oracle, unit, integration and sanitizer pointers, and `first_run`, the tier whose Bazel timeout kills the first run; a `kernel_oracle` whose carry arms leave a corner draw of fsla-devtools' `CORNERS` out; each owed or exempt with its reason; a stale `owed` is refused)
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

A kernel's oracle is its `kernel_oracle` (`bazel/oracle.bzl`): its arms are central cells, each a real call of the op compared with its fp64 reference. A kernel whose arms are carry cells draws every CORNER of fsla-devtools' `CORNERS` (`anti`, `cold`, `readonly`, `concentrated`, `onehot`, `flip`: the named regions a per-level draw does not reach) in some arm, so a corner is a cell of the oracle and a hand list of shapes is not one. A corner the kernel does not serve is a strict owed mark of its arm with its reason (the exception it fails with), a decision for the owner, never a skipped cell. `//:ratchet_coverage` refuses a `kernel_oracle` whose carry arms leave a corner draw out. A kernel whose arms are not carry cells (the producer's layer cells, decode's cells) has no carry corner to draw. A family of the source whose kernel is not built and declares no `kernel_oracle` is a line of the coverage backlog until its arms land (`bazel run //tools/lint:coverage`).

Blake (2026-12-08): "I think the validation framework is not needed, we just need tests. thats the standard way, we can do that in a structured way, even as oracle tests and then we also get correctness guarantees for free".

## Correctness during a climb

Use small timings to judge individual changes. Keep each change reproducible so a failure can be traced to the
step that introduced it. Run the full kernel oracle on the accumulated changes at a correctness checkpoint,
such as before committing and merging the batch. A timing miss calls for a performance investigation.
The oracle checks the answers. First-run timeouts and targeted checks of a changed hand-off still apply.

## Good

A component lands with its unit test, its oracle arms and its `:sanitize` tests; the oracle arms include a cell of every corner draw, each a real call of the op, a corner the kernel does not serve an owed arm with its reason.

## Bad

A kernel tested only through the layer's integration test; an oracle over a hand list of shapes; a corner draw the kernel does not serve left out of the arms.
