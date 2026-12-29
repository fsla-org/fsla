---
id: kernels/development-order
rule: Build complete components in the real skeleton. Reach the instruction and execution targets before moving on, or record Blake’s explicit decision to carry a performance gap forward.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: the order is read from the change's history
guide: docs/guides/components.md
---

A stub retains the real signature, storage and synchronization edges and performs the cheapest
shape-correct work. Implement one complete component at a time in the approved dependency graph.
For example, carry has scheduler, fold and readout components. A component can span several roles.

## One large piece at a time

Predict the time and complete the [instruction program and CPU replay](process.md#the-complete-program-first)
before timing. Measure the component in the real kernel with the supporting stubs, then with its
predecessors. Identify exactly what ran, including support work. Compare sparse and dense cases.
Use small timings to judge individual changes. Profile when time is poor or misses the prediction.

## Moving on

Before starting the next component or tuning across phases, record the evidence for each participating
component. Keep three judgments separate.

1. **Instruction floor.** Compare the integrated program's executed work by class and region with
   the fixed ideal, including preparation, handoffs, control and retirement.
2. **Execution floor.** Compare measured time with the hardware floor for the actual instruction
   stream and conditions. Explain exposed dependencies. Mark missing measurements as open.
3. **Product acceptance.** Check the applicable correctness, integration and release criteria.
   Record the scope that passed and any performance targets still open.

Proceed when the component is near both floors. If a performance gap remains, stop and present
the evidence to Blake. Only his explicit decision can authorize proceeding with that gap.
Record the affected cases, original target, measured or unknown gap, rationale, decision, owner
and next check in the development record. Keep the original ideal. Recheck affected evidence
when ownership, layout or synchronization changes.

This decision covers only the named performance gap. Preserve correctness, the approved design,
program review, static checks and the validation required for the claimed scope. A component
timing alone cannot establish product acceptance or a limit of the architecture.

Blake (2026-12-21): "i think the cpu replay and writing actual sass stuff is important, but a good way ive found is you break the
kernel down into atomic roles / pieces and you build each one at at time, measyre on their own, then add th enext, measure, etc. and
dont move onto next until the piece is near its floor. adn by roles i mean like ont atomic thing, not small slices, a large
independent chunk. and then you iterate by small timings and to test chagnes, and only do profiesl / large inspectiosn if you arent
getting good results or your presdiions being matched"; on adding it here: "ok".

## Good

The real skeleton contains all signatures, allocations and edges. Each component has a measured disposition against both floors before work moves on.

## Bad

Two components advance together because their combined time looks acceptable. Neither has separate evidence or an explicit decision covering its gap.
