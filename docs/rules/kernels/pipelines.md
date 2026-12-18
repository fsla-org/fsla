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

## The whole kernel

Hiding latency is a property of the whole kernel, never of one part of it. Every result a warp waits on is hidden by
work in flight: a stage, and equally a shared load, a shuffle, a global load, a barrier's answer and a reduction's hold
on its source registers, in every role and inside a role's own pass after its hand-off. The latency to hide is the one
the result has with every role of the kernel running, read from the kernel's own counters at the instruction that
waits; a latency measured alone, a component's or the card's, is its lower bound.

Blake (2026-12-17): "we need to adjust our guidacne to say that latency hiding is across a whole kernel not just one
part of it".
