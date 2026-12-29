---
id: kernels/uniform-switch
rule: Use checked exhaustive dispatch for runtime selection of a compiled implementation. Ordinary predicates may guard work within that implementation.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //:ratchet_r9_enforcement (dispatch chains), //:ratchet_drift_guards (device_switch_is_uniform: a device `switch`; switch_keeps_its_layers: the count assert, exhaustiveness, refusal and trap in the two primitives; every_family_dispatches_through_its_set: the seam reads each declared family's set), //:ratchet_gate_gaps (host_dispatch_is_arm_switch: a host `==`/`!=`, `switch`, ternary or two-instantiation ternary on a key field, in every file, arm_switch or not); //tests:unit (test_arm_switch and test_structure_switch run the refusal and the trap); review: the coverage sweep of a given set
---

Use `arm_switch` on the host and `uniform_switch` on the device when a key selects a compiled
implementation. Require a declared case set with a count check, compile-time exhaustiveness,
refusal of unsupported inputs at the seam, a trapping device default and a coverage sweep.
The deciding value must agree across the participants in the selected operation.

Keep ordinary participation, validity, last-use and bounded batch predicates in the common
implementation. They may suppress work or a tail fragment within the declared limits. Preserve
collective participation and test the empty, partial and full cases. Splitting an implementation
selector into separate predicates does not remove its dispatch obligations.

## Good

A range writer dispatches to a reduction compiled for its selected extent. A read worker
tests whether a bounded operand pair has a second fragment.

## Bad

An unchecked width selects one of several specialized reduction bodies. The final branch
silently executes the largest specialization for any unknown key.
