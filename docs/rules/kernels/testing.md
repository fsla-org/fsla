---
id: kernels/testing
rule: Each kernel has unit, integration and oracle tests, its oracle test calls the op at the corners of every active descriptor's range, a sanitizer row on its one-CTA cells, and runs first under a kill timeout.
applies-to:
  - "csrc/fsla/src/**"
  - "tests/**"
enforced-by: //:ratchet_coverage (the oracle, unit, integration and sanitizer pointers, and `first_run`, the tier whose Bazel timeout kills the first run; an oracle pointer of a kernel of an op that does not take its cells from the corners' derivation; each owed or exempt with its reason; a stale `owed` is refused)
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

A kernel's oracle test calls the op at the CORNERS of every ACTIVE descriptor's range (a kernel's own test adds the OWED descriptors that do not wait on it: `corner_cells("<op>", "<kernel>")`, the op's own cells the active ones alone): each ranged fact at its least and its most, each alone against the others' middle, and every fact at its least and at its most together. The cells are DERIVED from the descriptor files through the registry by the op's corners' derivation (`corner_cells("<op>")` of `tests/oracle/<op>_corners.py`, `tools/lint/coverage.py`'s `CORNERS_MODULE`), never a hand list, so a descriptor added later brings its own cells. A corner the kernel does not serve is a strict owed mark with its reason (the cell's name to the exception it fails with and why), a decision for the owner, never a skipped cell. The test module takes its cells from the derivation: `//:ratchet_coverage` refuses an oracle pointer of a kernel of an op whose module does not import `corner_cells` from it and call it for the op. A family of the source whose kernel is not built has no declaration to check; it is a line of the coverage backlog until its kernel lands declared (`bazel run //tools/lint:coverage`).

Blake (2026-12-08): "I think the validation framework is not needed, we just need tests. thats the standard way, we can do that in a structured way, even as oracle tests and then we also get correctness guarantees for free".

## Good

A component lands with its unit test, its oracle cells and its `:sanitize` tests; the oracle cells are the corners of every active descriptor, `corner_cells("prefill")`, each a real call of the op, a corner the kernel refuses a strict xfail with its reason.

## Bad

A kernel tested only through the layer's integration test; an oracle test over a hand list of shapes; a corner the kernel does not serve left out of the cells.
