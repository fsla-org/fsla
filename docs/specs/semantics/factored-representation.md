---
id: semantics/factored-representation
spec: Per-leaf objects are kept as their per-level factors and expanded only where they are used, never written to memory.
applies-to:
  - "csrc/fsla/src/**"
  - "fsla/ops/**"
---
## What

The write weight, each term of the read and the decay rate factor over levels. A leaf's digit is a pure
function of its index. Each product stores `sum_l B_l` digits. A read with G terms stores G such products per head
and sums their contributions into one vector. The `prod_l B_l` expansion of a product or a sum of products exists
only inside the consumer that needs it, in registers or shared memory, for as long as one tile takes. The same
restriction applies to a support bitmap or a schedule over leaves.

## Why

Blake (approved 2026-12-01): "Never write a tokens-by-leaves object to memory: keep the per-level factors and expand them
where they're used."
