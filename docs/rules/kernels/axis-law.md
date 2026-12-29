---
id: kernels/axis-law
rule: The matcher derives a finite arm key from validated facts. Each arm fixes its capacities and instruction forms. Runtime geometry and addresses must fit that arm.
applies-to:
  - "csrc/fsla/src/**"
  - "hardware/**"
enforced-by: //:ratchet_drift_guards (arm_axes)
---

## Compiled or run time

Declare each specialization axis and its legal values. Compile an arm for each reachable key.
The matcher must cover the supported contract and reject unsupported inputs before launch.
Keep register fragment shapes, static indices and storage bounds explicit. A runtime loop may
repeat a fixed fragment operation without indexing a register array dynamically.

Within those bounds, a device plan can select geometry, ownership, addresses and repeat counts.
Prove that every legal choice fits the compiled arm. Include tails and all live combinations of
resource owners. If a runtime choice selects a compiled implementation, follow the
[dispatch rule](uniform-switch.md).

## Good

Carry compiles a channel share and depth. Writers in one grid may have different box shapes,
tile extents and worker assignments. Every choice stays within the arm's storage bounds.

## Bad

Compiling an arm for each observed sequence length, or relying on typical sparsity to fit a buffer.

## Why

Blake (2026-11-22): "either the value is from a known support runtime set, e.g. our supported d_v (handled by
padding), sm count, etc, that we precompile for, or its a true runtime value that hte knerle doesnt compile for and
reads at runtime, no in-between".
