---
id: kernels/process
rule: A kernel's first pass implements Blake's approved design and these rules, never a design pick of its own and never a form known to be slow; then it is hill-climbed with warpline to its floor.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: whether a choice is the design's is read against the kernel's spec
guide: docs/guides/building-with-warpline.md
---
Occupancy, warp counts, specialization, tiling and register splits are design picks, stated in the kernel's spec. The hill climb reads each change in the kernel's stamped run against warpline's floor until the floor is reached.

## Good

The kernel is built to its spec's launch shape and roles; an optimization beyond them is taken in the first pass only by priority and return, the rest noted for the hill climb.

## Bad

An agent changes a kernel's warp count and occupancy because it measured faster, without the design changing.

## The DAG first

A component is written in its DAG form from its first line. Before code, its spec states the DAG: each level of work, what
each level waits on, how many stages are in flight, and the registers the stages in flight hold. The first build issues every
level a stage ahead of its use and never waits on work it just issued. A serial form is no acceptable intermediate, even to
reach the oracle sooner: the stubs and the oracle's test come first ([development order](development-order.md)), the component
itself is never written serially. The nodes of the graph are optimized afterwards; the graph is the design
([a loop a level](../../guides/ilp.md#a-loop-a-level), [do and don't](../../guides/ilp.md#do-and-dont)).

Blake (2026-12-09): "shouldnt our rule be always write the DAG form first, not correctness first? its easy to be correct, its
hard to performant. once you get into a correct but inefficient solution, it seems hard to get out of it and you have to
refactor a bunch of code you could have just done correctly from the beginning"; "the DAG is the most important thing. you can
always optimize the nodes within the DAG with instruction tricks etc, but the actual computation graph is the design itself,
if its wrong the whole thing is going to be wrong".
