---
id: kernels/one-body
rule: Dense and sparse are plans of one body per op family, never a second body.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //:ratchet_drift_guards (one_body_per_family)
---

## Good

One body consumes explicit token lists or consecutive runs from the same instruction format.

## Bad

A dense copy of a kernel beside its sparse one.
