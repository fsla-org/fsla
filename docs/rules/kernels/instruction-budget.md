---
id: kernels/instruction-budget
rule: Trace ownership and budget each complete component before implementation. Compare compiled work with the budget by region. Justify repeated preparation and verify output multiplicity.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: compare the worked tile, ownership and budget with the implementation spec's irreducible work, the compiled listing and the region counts from warpline (docs/guides/floors.md#a-kernels-measurements)
guide: docs/guides/components.md
---

## Work ownership before warp roles

For each complete component, trace a representative execution tile from its raw inputs to its final outputs
before choosing warp roles. Apply the same review to an existing design when revising how it distributes work.
Keep the trace with the implementation guide or the code. Reuse the component's DAG and instruction program.

1. Derive the useful arithmetic, bytes and required output order from the contract. Work through actual indices
   for a full tile and a case that changes ownership or participation, such as a tail or skewed support.
2. For each intermediate, name the producing lane or group, its consumers, how often it is formed, where it
   lives and when it can be overwritten. Count repeated loads, address calculations, mask scans, expansions
   and layout conversions. Eliminate a transformation when the producer can emit the consumer's layout directly.
3. For independent items, compare a complete item per lane with cooperative processing. For irregular lists,
   check whether warps can claim disjoint output ranges and find their starting positions cheaply. Include the
   cost of seeking, imbalance, inactive lanes and the final partial batch. Show that every required output is
   covered exactly once or combined by the prescribed reduction.
4. Name the dependency each exchange or synchronization protects. Account for publication, visibility and
   reuse. Compare batching and register reuse with their costs in live registers, shared storage and waits.
   Compare within-warp interleaving and independent workers. Justify each dedicated role.
5. Give the minimum plausible instruction counts by class and region, including control and data movement.
   Before timing, check the compiled SASS against the program. Distinguish static sites from executed counts.
   During tuning compare the executed work with the budget and the elapsed time with the floor for that work.
   A component can reach its execution floor while still doing avoidable work.

Apply the component development order before combining phases. Identify any stand-in consumers in the evidence
and limit the conclusion to the work measured.

## Sharing and replication

Count repeated work across lanes, warps, teams and CTAs. Prefer one owner for each reusable
intermediate. Replicated preparation needs a comparison against communicating the result.
Include address generation, bandwidth, publication, register and slot lifetimes, synchronization
and delays on the critical path. State the scope that wins and check it against the compiled
program. Prove separately that every output update, arrival and other side effect occurs exactly
as often as the contract requires.

## Scheduled work and single-thread issue

For each role, start with a lane that takes an independent item from its first lookup through its last
local use. Compare wider batches with splitting the item at the hardware operations that need cooperation.
State the lane's item, the warp's batch, the issuing thread or group, the register stages in flight and
the depth of each storage ring separately. Justify any coupling between them.

Charge each consumer for interpreting the schedule. Bind a field at the longest lifetime its inputs and
register budget permit. An independent instruction carries or references everything needed to interpret
it. Pipelining may overlap instructions. Reuse across them requires an explicit dependency and lifetime.
A repeated body can reuse its decoding even when its input references advance.

For an operation issued by one thread, evaluate keeping the same elected issuer across a run of ready
operations. Check the compiled loop for repeated elections, operand moves, convergence and waits on
register reuse. Price the whole path through preparation, handoff, issue and retirement, including the
slowest participating lane and any work serialized per request.

## Good

Eight lanes each load a pair of IDs once. The trace shows which channel lanes use each pair, how the warp
broadcasts it and which lanes still participate on the tail. The budget includes the broadcasts and the
compiled listing confirms the loads. A window-wide result is published once behind an existing barrier.

## Bad

Every warp rebuilds the same list to avoid a barrier. The estimate counts only useful arithmetic, omits
the list traversal and charges one expansion even though the inner loop repeats it for every channel.
