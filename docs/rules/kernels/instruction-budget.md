---
id: kernels/instruction-budget
rule: A component's instruction counts are stated before it is written and compared with the compiled kernel's instruction stream by region, against the irreducible work its kernel's implementation spec states; work is hoisted to the lowest frequency that serves it, and no warp does work another warp also does.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: the regions of a kernel's counters session (warpline's grouping of its instruction stream, docs/guides/floors.md#a-kernels-measurements) read against the stated counts and the irreducible work
guide: docs/guides/components.md
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

## Good

A per-window derivation is done once a CTA, published behind a barrier the kernel already pays.

## Bad

Every warp recomputes the union list to avoid a barrier; an address computed in the inner step that depends only on the window.
