---
id: kernels/instruction-budget
rule: A component's instruction counts are its work function's -- what the floor model prices -- stated there before the component is written and compared with the compiled kernel's counts by region; work is hoisted to the lowest frequency that serves it, and no warp does work another warp also does.
applies-to:
  - "csrc/fsla/src/**"
  - "measure/floors/**"
enforced-by: `:floor` (the `:time` session's output against warpline's floor of the work function, docs/guides/floors.md) and review: the regions of a kernel's `:inspect` (warpline's grouping, docs/guides/floors.md#a-kernels-measurements) read against the work function's counts
guide: docs/guides/components.md
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

## Good

A per-window derivation is done once a CTA, published behind a barrier the kernel already pays.

## Bad

Every warp recomputes the union list to avoid a barrier; an address computed in the inner step that depends only on the window.
