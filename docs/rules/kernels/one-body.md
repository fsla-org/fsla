---
id: kernels/one-body
rule: Dense and sparse are plans of one body per op family, never a second body.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //:ratchet_drift_guards (one_body_per_family)
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

## Good

One body walks a level by its lists or whole, as its descriptor says.

## Bad

A dense copy of a kernel beside its sparse one.
