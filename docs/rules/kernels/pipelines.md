---
id: kernels/pipelines
rule: Demonstrate overlap in the integrated program. State ownership, capacity, completion and safe reuse for each resource. Justify depth with dependency and throughput evidence.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: a tenant's two edges are read from its ledger
guide: docs/guides/pipelining.md
---

For every resource name the producers, consumers, acquisition point, capacity and maximum
live work. Show when new contents become readable and when the last use of old contents
allows an overwrite. Include the synchronization scope, phase or generation, and any
required proxy fences. A completion wait alone cannot prove that a previous reader finished.

Issue independent work when inputs and storage permit. Wait at the latest safe point before a
dependent access or reuse. Show the work covering each latency in the compiled program.
Account for exposed dependencies, startup, drain, empty work and phase transitions.

## Good

A team prepares the next operands in registers while an MMA uses its only tensor input slot.
The team probes the completion early and waits before overwriting that slot. A separate
two-slot instruction ring credits each page after its last reader.

## Bad

A producer immediately overwrites a landing because its own transfer completed, while a
different warp can still be reading it.

## Depth

Count in-flight work, storage slots, issue batch size and independently progressing groups
separately. A ring may use full and empty barriers, an explicit ownership protocol or another
mechanism that proves both edges. Choose depth from the legal resource budget and measured
benefit for the complete kernel.

Blake (2026-12-02): "ring size need not be fixed, it is based on what is needed to hide latency, and what resources are
available, this is the case of all pipelining in kernels"; "free to tune, as with all pipelining, its supposed to scale
by card anyway, based on avilable resources".

### One allocation policy

Allocate competing resources in one place. Prove the minimum viable assignment fits each
arm, then account for every concurrently live allocation. A measured priority order works
for independent increments. Compare complete feasible allocations when increasing one depth
reduces another resource or changes residency. Test the limiting cases.

Blake (2026-12-21), on one function handing out depth in order until the memory runs out: "yes, build it"; "that should also
be a gneeric rule for other kernels".

## Where an operand waits

For global operands compare asynchronous shared staging with direct register loads.
Account for reuse, transfer granularity, load-to-use distance, register lifetime, shared
traffic and pressure on the memory queues. Use the path that sustains the required work
within the kernel's budget.

Blake (2026-12-21): "you should be pipelining in smem unless you are going to reuse the operand for a lot of compuation, e.g.
directly in registers or moving it into tmem for many steps, so the relative latency is low".

## The whole kernel

Inspect the complete program with all roles active. Include the register holds of stores and
reductions, barrier probes, shared loads and shuffles. A latency seen in isolation can grow
under contention. Use counters at the waiting instruction to investigate missed predictions.

Blake (2026-12-17): "we need to adjust our guidacne to say that latency hiding is across a whole kernel not just one
part of it".
