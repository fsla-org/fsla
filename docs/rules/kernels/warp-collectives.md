---
id: kernels/warp-collectives
rule: A warp collective never sits under a short-circuit or a lane-divergent predicate. Every handoff orders all participating writers and readers. Declare barrier-free regions.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //csrc/fsla:ast_grep (warp_collective_shortcircuit, leader_only_fence), //:lint_standards (check_barrier_free_regions), review of the ordering chain and its scope
guide: docs/guides/debugging-hangs.md
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

## Publication and reuse

For every handoff, show the ordering from each producing lane's data access through publication
to each consuming lane's access. Before reuse, show how the last reader finishes before the
next write. Cover the actual participants, memory spaces, synchronization scopes and proxies.

A fence orders the issuing thread's accesses. When independent lanes rely on fences, every
participating lane must execute its fence. A leader can publish or acquire on behalf of peers
when synchronization orders their writes before its release and their reads after its acquire.
Show both links in the code or guide. A register broadcast alone transfers no memory ordering.
A warp barrier covers only its participants. Preserve the completion and proxy ordering required
by asynchronous operations.

## Good

All CTA writers reach a CTA barrier before one lane publishes with a device-scope release.
After a matching acquire, the consuming leader joins all reading lanes in its warp at a warp
barrier before they load the data. Readers in other warps would need a wider handoff.

```
auto b = lane_broadcast(x);   // every lane
if (part) use(b);
```

## Bad

One lane fences and signals completion while peer writes are still unordered. A reader
broadcasts a ready flag and its peers load the data with no synchronization after the check.

```
if (part && lane_broadcast(x)) ...   // splits the warp at the collective
```
