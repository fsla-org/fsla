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

## Work ownership and data lifetime

Describe a scheduled item by the data it needs, the result it owns and the operations
it repeats. Separately state which worker executes it and how the worker locates each
operand. Changing the number of buffers can change the wait schedule without changing
which contributions the item owes. Keep the logical item independent of its neighbours
unless the arithmetic or an explicit dependency requires their order.

Trace each input from its producer through its last reader. Keep reusable work local to
a lane or warp where possible. Compare the cost of recomputing a small value with the
storage, transfer and synchronization needed to share it. A worker may release an ID
page after its final register capture while its tensor operand remains busy. Acquire the
next resource just before the first access that needs it. Before overlapping phases,
account for every buffer and register range they hold at the same time.

The resource contract is the same across memory spaces. The implementation depends on scope.

| Scope | Placement and lifetime |
|---|---|
| Registers | Keep a fragment through its last use. Check the live range and dependency chain in the compiled code. |
| CTA shared memory | `SmemLayout` assigns named tiles and their launch budget. The kernel plan lays out the buffers inside each tile. |
| Tensor memory | The kernel plan assigns column ranges. A dependent accumulator keeps its issuer. Retire hardware reads and writes before reusing the columns. |
| Cluster | Count incoming transfers at the receiver and return reuse credits after the last reader. A local barrier alone cannot release a peer's storage. |
| Global memory between launches | Keep the buffer live through its last use. Ordinary launches on one stream can reuse storage in stream order. Across streams, order the next write after every last use and account for allocator lifetimes. Overlapping dependent launches need their own dependency before aliasing. |

For example, the backward host bindings in `fsla/ops/prefill_backward.py` retain the
denominator gradient through both carry and intra. Once the carry scan has consumed the
numerator gradient, intra can use the vector cotangent and reciprocal instead. Releasing
a reference makes storage eligible for reuse only when no other owner retains it. Check
the actual peak before attributing a memory saving to a shorter lifetime.

## Sharing a resource

Use the headers in `csrc/fsla/src/common/resource/` for the parts of a handoff that the
participants share. Each kernel supplies its keys, live counts, storage layout and completion
events. These are separate decisions.

| Decision | Mechanism | What the caller must establish |
|---|---|---|
| Which copy | `Shards<Slot, Count>` or `shard_index(key, count)` | A positive count. Owners mapping to one copy agree on admission order. |
| Which stage | `Stages<Depth>` for an ordinal, `Visit<Depth>` for a cursor or `Ring` for a run-time depth | A positive depth fixed for the lifetime of the ring. Advance on actual uses of that shard. |
| When data is ready | `Credit` or a hardware completion | Count every writer and order all its stores before publication. |
| When storage is free | The other barrier in `Credit` | All readers have finished, including asynchronous hardware reads. |
| Who takes the next turn | `TensorTurn<Warps>` for two alternating groups | Both groups agree on their sides and each contributes exactly one arrival per warp per turn. |

All types above live in `fsla::resource`. An owner key selects an address. It grants no right
to write there. If the participants already own disjoint slots, the indexing helpers alone
suffice. A tensor-memory column or a dynamic shared offset can use the index without
embedding any barrier in its storage.

For example, with four groups, two shards and three stages, groups 0 and 2 visit shard 0,
and groups 1 and 3 visit shard 1. In each shard, visits 0, 1, 2, 3 select stages 0, 1, 2, 0
with parities 0, 0, 0, 1. Count visits in the order of use of that shard. Two groups each
counting their own first visit as zero would collide. Keep a shared ordering proof even
when every group computes its own ordinal. For a runtime depth, start a zero-initialized
`Ring` and pass the same depth to each advance. Its lap also distinguishes initial fill.

### Looking ahead without advancing

The cursor is the current visit. For a fixed depth, `cursor.next()` returns the following
visit without changing the current one. For a runtime ring use `cursor.next(depth)`. The
next visit wraps the stage and flips parity together. Neither call touches memory or signals
a barrier. Assign the returned cursor after retiring the current work, or call `advance`
when no lookahead is needed.

In the [readout loop](blackwell/readout.md#the-stage-graph), the warp keeps its current
slot while it probes the following run. It needs another run, a distinct live slot and
a successful readiness test by every lane before loading early. A failed probe leaves
the normal wait in the next iteration. The current slot still needs its own last-reader
fence and warp join before refill. At depth one, the next visit names the same storage
with opposite parity, so the cursor alone cannot enable an overlapping prefetch.

Compare the integrated loop with the original instruction sequence when adopting a helper.
Check wrap arithmetic, register lifetimes, convergence, wait placement and the final partial
run. A private ring can use just the cursor. Adding a credit barrier to a ring that already
has a sufficient hardware completion would create an unnecessary dependency.

### Fixed participants

`ResourceSlot<T>` keeps a payload beside its ready and free barriers. Initialize the barriers
with the actual writer and reader arrival counts, then complete initialization and visibility
before anyone uses the slot. For an ordinary shared payload, call `reserve` and `publish` on the
writer side and `acquire` and `release` on the reader side with the slot's shared base address.
Pass the current parity to both waits. Each releasing warp elects one lane. On a fresh ring the producer may reserve stage zero immediately.
For a stage's generation p, wait for the preceding release at parity p XOR 1 before reuse.
Publish at p. Readers wait at p, finish the last access and return credit. Parity wraps
after two generations, so the producer must stay within the credits even across empty work.
An explicit empty record consumes a visit. Work that emits no record consumes none.

For ordinary shared stores, `Credit::publish` runs the block fence on each participating lane,
joins the warp, then arrives once from lane zero. For tensor copies or MMA reads use their
own transaction and completion protocol. A software arrival cannot certify hardware completion.
The [carry page ring](blackwell/carry.md#resource-lifetime) uses one writer warp and four
reader warps. The reader can return a credit after its final payload capture even if it still
has arithmetic to perform on the captured values.

### Alternating tensor results

A tensor turn protects one result shared by two fixed groups. Side zero starts. Each side
waits on the opposite parity before accessing the result. Release only after the final
tensor loads complete and the participating lanes have joined. A closing group has one warp
continue passing empty turns for its whole group until both sides have closed. This lets
a stream with no stripes finish beside a busy stream. Finish restores the initial turn.
This protocol requires two ordered sides and one to 32 warps per side. It does not arbitrate
arbitrary competing writers.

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
