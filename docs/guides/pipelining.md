# Pipelining a kernel

Plan how to keep the limiting resource busy across the whole kernel. Follow the
[pipeline rule](../rules/kernels/pipelines.md).

## Design the steady state first

Draw a timeline for each role and its interacting peers. Mark the independent items, issue
points, first dependent uses, last readers and reuse points. Count the register values,
shared slots and tensor storage that must coexist. Include the first and last items, partial
batches, empty work and phase transitions. Compare software interleaving with independent
workers using the same resource envelope. Check the timeline against the integrated build.

A kernel is priced at the LARGEST of its floors (issue, tensor, shared, DRAM), and its design names the overlap that
makes it so: which stream binds, and how every other phase runs under it -- the next stage's loads issued before it, a
second item in flight, steps interleaved. Never instructions alone, and never "fits in the headroom" without the
structure that puts it there.

- A phase between barriers that idles the binding stream is a design defect: overlap it, or show that no overlapped
  form exists within the resources (shared memory, registers) and price it serial. A line is never lowered to admit a
  serial phase.
- The same defect at the warp level: a phase whose warps stall on one dependent chain (low issue, about one eligible
  warp a scheduler) interleaves independent work into it -- the next entry, the next item's loads.
- Work moved across a rendezvous is priced on the critical path first: reordering around a barrier cannot shorten
  warps that all do the same work.
- Latency is hidden across the whole kernel, never one part of it. The timeline covers every result the warp waits on
  -- a shared load, a shuffle, a global load, a barrier's answer, a reduction's hold on its sources -- inside a role's
  own pass as much as at a stage, and the distance each needs is its latency with every role's traffic running, which
  the kernel's counters show at each waiting instruction. The card's latency of an operation run alone is a lower
  bound: a distance that hides it can still leave the warp blocked in the composed kernel.

A kernel's `:inspect` shows this from its counters and, where it has one, its stamped runs: a measured phase that leaves the floor's binding stream idle is time
the design must explain, a serial phase with its reason or named as a miss ([floors](floors.md#a-kernels-measurements)).

## Work in flight and storage depth

Depth counts slots of a resource. Batch size counts the operations issued together.
Workers can advance distinct instruction streams. These quantities may differ even within
one phase.

For example, a carry team can expand a pair of fragments in registers while an earlier
MMA uses the team's tensor input. Probe completion before expansion, wait before writing
that input, and signal readiness only after the stores are ordered. This overlaps work
with one input slot. A two-slot page ring independently allows a producer to publish
another page. The ring's depth says nothing about how many tensor inputs are available.

For each resource, identify the event that grants ownership and the event that returns it.
Use full and empty barriers for a ring when appropriate. A named CTA barrier can order
a role handoff. Hardware completion, including a copy's landing, still needs its own proof.
Document the generation invariant when using loop parity. Compare feasible allocations
together when one buffer's depth changes another buffer's capacity or the number of
resident CTAs.

## The two edges of an asynchronous write

An asynchronous write -- TMA, `cp.async.bulk`, `wgmma`, `cp.async` -- has two hazards, and a wait covers only one:

- its COMPLETION edge (read after write): the wait or barrier phase behind which the first read of the new contents
  stands;
- its ISSUE edge (write after read) comes after the final read of the previous contents
  by every participant. A warp waiting for its own copies cannot by itself retire a peer's reads.

For every asynchronously written allocation, record both edges and the participants they
cover. Include the ordering required when accesses cross proxies.

## Work between an issue and its wait

A warpgroup that issues its steps, commits and at once waits (`wgmma.wait_group 0`) idles its warps for the steps'
whole run and the tensor pipe for the rest of the window. Work that reads none of the group's accumulators -- the next
window's fill, a copy's issue, an arrival -- goes between the issue and the wait. A kernel's `:check`'s `wait_after_issue`
counts a `WARPGROUP.DEPBAR` leaving no group in flight whose nearest `HGMMA` is followed by no work of substance (a
load or store, an asynchronous issue, a barrier arrival); a wait kept straight after its issue is declared with its
reason.

## A role's wait

A role's long wait for work suspends at its barrier (`mbarrier.try_wait`); a plain `test_wait` loop spins a test and a
branch a trip. A readiness test a warp branches on is one vote of the warp, never each lane's own read under a
collective.
