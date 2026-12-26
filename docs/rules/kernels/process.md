---
id: kernels/process
rule: A kernel's first pass implements Blake's approved design and these rules, never a design pick of its own and never a form known to be slow; then it is hill-climbed with warpline to its floor. A kernel's roles are first written as complete instruction-level programs, replayed on the CPU, lowered and compared against what the compiler emits, and reviewed, before the kernel is timed.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: whether a choice is the design's is read against the kernel's spec
guide: docs/guides/building-with-warpline.md
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

Occupancy, warp counts, specialization, tiling and register splits are design picks, stated in the kernel's spec.
The climb closes two gaps for each complete component. Compare its time with warpline's floor for the instructions
it executed, and their counts with the irreducible work in its implementation spec. Use the small timings
specified by the development order to judge individual changes.

## Good

The kernel is built to its spec's launch shape and roles; an optimization beyond them is taken in the first pass only by priority and return, the rest noted for the hill climb.

## Bad

An agent changes a kernel's warp count and occupancy because it measured faster, without the design changing.

## The DAG first

A kernel is designed and built DAG first. Before code, its graph is worked out: each level of work, what each level waits
on, how many stages and loads are in flight ahead of use, and the registers the stages in flight hold. That graph lives in the
kernel's implementation guide (`docs/guides/<family>/`) or in the code,
and is kept true as the code changes; where it is a free axis it is taken by measurement. The first build issues every level a
stage ahead of its use and never waits on work it just issued. A serial form is no acceptable intermediate, even to reach the
oracle sooner: the stubs and the oracle's test come first ([development order](development-order.md)), the component itself is
never written serially. The nodes of the graph are optimized afterwards; the graph is the design
([a loop a level](../../guides/ilp.md#a-loop-a-level), [do and don't](../../guides/ilp.md#do-and-dont)).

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

The carry's roles each have a complete program; the compiled listing differs from it by named, fixed causes
(64-bit address formation, a value not provably warp-uniform, a guarded reduction ptxas lowers to a branch), each
removed before the kernel is timed.

### Bad

A role written directly in CUDA, timed, and tuned against the card's clock, its compiled code never compared with
an instruction-level target.

Blake (2026-12-17): "the process of writing actual sass first and then compile with the loop is also generic but more
involved"; on the draft of this section: "seems fine".
