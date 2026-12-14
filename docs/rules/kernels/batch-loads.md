---
id: kernels/batch-loads
rule: A tensor step's register operand that comes from shared memory is read with a batch load in the operand's own layout; scalar loads feeding a step are a finding that needs a declared reason.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: each kernel's `:check` (its declared bound on `step_port`, the shared loads a step moves); review: that the load is a batch load laid out as the operand
guide: docs/guides/atoms.md
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

## Good

A fold step's rows' bytes read by one transposed matrix load a warp (`load_matrix_x2_transposed`), a thread's two rows the two
digits the load hands it, and its four tokens' factors by one 16-byte load.

## Bad

A byte load a coefficient: eight scalar loads a thread a step where one batch load serves the whole warp, or an operand laid
out so that only scattered loads reach it.

Blake (2026-12-09): "why were we not using ldmatrix / batch loading in the first place? shouldnt it be standard that using
scattered individual loads is a red flag"; on the rule as worded, "this is fine".
