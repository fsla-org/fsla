---
id: kernels/linting
rule: Each kernel passes warpline's static checks in every build, a kept signature declared beside the kernel with its count and reason.
applies-to:
  - "csrc/fsla/src/**"
  - "bazel/kernel_declarations.py"
  - "bazel/checks.bzl"
enforced-by: each kernel's `:check` (`kernel_checks` beside the kernel: warpline's comparison of the kernel's own units with the allowances and bounds its arguments state), its `:lint` (the source lints about a kernel), //:checks.declarations, //:ratchet_gate_gaps (shipped_arm_keeps_local_memory: a shipped arm may not allow a stack frame or a spill)
guide: docs/guides/ptxas-signatures.md
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

Every compiler notice has a disposition, and a stamped arm's allowances are its kernel's, selected on its stamp level (`allow(..., where = {"stamp": [...]})`). A lesson the checker holds is one of its rules, refused in every build with fsla's note on it (`bazel/checker_guidance.json`, shown by `.claude/hooks/guidance.py` when an edit's kernel code matches the rule's triggers): a load issued a stage ahead of its use and a ring at fixed registers (`load_in_trip`); a value no other warp reads kept in a register (`store_reload`); shared stores fenced before the arrival that hands them to a step (`store_unfenced`); a step's accumulators read only after its own wait, its operands written before its commit group (`mma_serialized`, `step_serialized`, `accumulator_moved`); steps a straight block, never a rolled loop of a run-time count (`step_rolled`); every toolkit notice read against the ledger (the notice rules).

## Good

A kernel keeps one guarded convergence call and allows it in its `kernel_checks` with the count 1 and why.

## Bad

A stack frame in a shipped function, an allowance with no count nor reason, or a kernel's allowances kept anywhere but its `kernel_checks`.
