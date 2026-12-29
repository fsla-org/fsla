---
id: kernels/process
rule: Implement the approved dependency graph from the first build. Before timing, write and replay complete instruction programs, check the integrated compiled code and obtain outside review. Keep the ideal fixed and record decisions on open gaps.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: whether a choice is the design's is read against the kernel's spec
guide: docs/guides/building-with-warpline.md
---

Occupancy, warp counts, specialization, tiling and register splits are design picks, stated in the kernel's spec.
Track the instruction floor, execution floor and product acceptance separately.
Follow the [component gates](development-order.md#moving-on) for each complete component.
A spill, missed throughput target or difficult lowering leaves the ideal in force.
An open performance gap requires Blake's explicit decision before moving on.

## Good

The kernel is built to its spec's launch shape and roles; an optimization beyond them is taken in the first pass only by priority and return, the rest noted for the hill climb.

## Bad

An agent changes a kernel's warp count and occupancy because it measured faster, without the design changing.

## The DAG first

Before code, work out the dependency graph, what each level waits on, how much work
can overlap and which registers and storage remain live. Keep the graph current in the
implementation guide or code. The first build implements that graph, including any
planned overlap. A serial placeholder for the real component would conceal its dependencies.

Issue independent work when inputs and storage permit. Wait at the latest safe point before
a dependent access. Account for unavoidable waits, including first use and drain. Follow the
[pipeline rule](pipelines.md), [loop scheduling guide](../../guides/ilp.md#a-loop-a-level)
and [examples](../../guides/ilp.md#do-and-dont).

A kernel's spec states its design in the project's view: its roles, the edges between them, its contracts (operands, formats,
outputs) and Blake's rulings. It does not state the instruction-level schedule (stages in flight, registers, loads ahead).

### Good

The spec names the roles, edges and contracts; the implementation guide holds the stage graph and its registers, and the code
matches it.

### Bad

The spec lists stages in flight and register counts, or the code is written serially with the graph meant to follow.

Blake (2026-12-09): "shouldnt our rule be always write the DAG form first, not correctness first? its easy to be correct, its
hard to performant. once you get into a correct but inefficient solution, it seems hard to get out of it and you have to
refactor a bunch of code you could have just done correctly from the beginning"; "the DAG is the most important thing. you can
always optimize the nodes within the DAG with instruction tricks etc, but the actual computation graph is the design itself,
if its wrong the whole thing is going to be wrong".

Blake (2026-12-12): "the DAG thing is more about hwo to think about kernels, the carry spec is its design in our overall view
of how to make them properly".

## The complete program first

After the DAG and before any timing, each role of the kernel is written as a COMPLETE PROGRAM at the instruction
level: every preparation step, loop transfer, partial tile, hand-off, address and wait, with its registers assigned.
It is the kernel as it should execute, and it is held to the facts first: replayed on the CPU over real cells and
synthetic edge cases until it matches the oracle's arithmetic at every step. It is then lowered to PTX and compiled,
and the compiled listing is compared with it instruction by instruction; where they differ, the source or the
lowering changes, not the target. The kernel's static check passes on the compiled code, a whole-CTA schedule of
the programs states who waits on whom, and outside reviews of the programs and the compiled code run until a round
finds little. Only then is the kernel timed on a card ([complete programs](../../guides/complete-programs.md)).

### Good

The carry's roles have complete programs. The review identifies and prices every difference
in the integrated listing. Measurements show which gaps remain and inform the next lowering.

### Bad

A role written directly in CUDA, timed, and tuned against the card's clock, its compiled code never compared with
an instruction-level target.

Blake (2026-12-17): "the process of writing actual sass first and then compile with the loop is also generic but more
involved"; on the draft of this section: "seems fine".
