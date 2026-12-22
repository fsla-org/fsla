---
id: kernels/pipelines
rule: Overlap holds two stages in flight with full and empty barriers, and every asynchronous write states its issue edge and its completion edge.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: a tenant's two edges are read from its ledger
guide: docs/guides/pipelining.md
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

A wait covers only completion; the issue edge is the barrier after the last read of the old contents by any warp. A role-to-role hand-off between whole warps may be a named barrier.

## Good

A TMA writes a stage after the empty barrier the readers' last read arrives on; the readers wait on its full barrier.

## Bad

A copy issued after the issuing warp's own wait, while another warp may still be reading the old bytes.

## Depth

A ring's depth is not fixed: it is what hides the latency, within the resources the card leaves. Every kernel's
pipelining scales by card, from the descriptor and from the arguments that can be switched on at compile time without a
blowup, in the kernels' order of precedence; decode's ring cap is such a depth.

Blake (2026-12-02): "ring size need not be fixed, it is based on what is needed to hide latency, and what resources are
available, this is the case of all pipelining in kernels"; "free to tune, as with all pipelining, its supposed to scale
by card anyway, based on avilable resources".

### One ordered division

A kernel whose rings compete for shared memory divides it in ONE place, by one ordered list. Every ring first gets the least
depth it runs at, a fit proved at compile time for the worst shape of the arm; then the list grants further depth, one ring
at a time, while it fits. The order is by what each step of depth is measured to buy. A card or a shape with less room loses
depth from the end of the list: no ring has a rule of its own for running short, and no memory is held for a depth another
ring could use.

Good: one function takes the arm's room and a shape's bytes a stage and returns every ring's depth, and each place in its
list is backed by a timing with and without that step of depth.

Bad: each ring sized by its own constant, one of them doubled into whatever is left, and a shape that does not fit handled
by a special case.

Blake (2026-12-21), on one function handing out depth in order until the memory runs out: "yes, build it"; "that should also
be a gneeric rule for other kernels".

## Where an operand waits

An operand from global memory is pipelined through SHARED MEMORY, by an asynchronous copy: a copy in flight holds a stage,
where a load in flight holds its registers until it lands, and registers are what bound how many can be in flight. A load
straight into registers, or a move into tensor memory, is for an operand reused by much computation once it is there, so its
latency is small beside its use. A copy still lands through the shared-memory pipe: where that pipe binds, the copies'
number and their scatter are what to cut.

Blake (2026-12-21): "you should be pipelining in smem unless you are going to reuse the operand for a lot of compuation, e.g.
directly in registers or moving it into tmem for many steps, so the relative latency is low".

## The whole kernel

Hiding latency is a property of the whole kernel, never of one part of it. Every result a warp waits on is hidden by
work in flight: a stage, and equally a shared load, a shuffle, a global load, a barrier's answer and a reduction's hold
on its source registers, in every role and inside a role's own pass after its hand-off. The latency to hide is the one
the result has with every role of the kernel running, read from the kernel's own counters at the instruction that
waits; a latency measured alone, a component's or the card's, is its lower bound.

Blake (2026-12-17): "we need to adjust our guidacne to say that latency hiding is across a whole kernel not just one
part of it".
