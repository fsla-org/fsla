# Instruction-level parallelism and the shape of a step

What ptxas does to a step's source, and the source shapes that keep a step one scheduled block with its latencies
hidden. The rules are [`rules/kernels/mma.md`](../rules/kernels/mma.md) and
[`rules/kernels/instruction-budget.md`](../rules/kernels/instruction-budget.md). Each compiler fact here was read off
SASS; a new toolkit or architecture re-reads it from its own build (`bazel build //:listing --output_groups=+sass`).

## The compiler's scheduling

1. THE EMITTED DISTANCE IS THE LATENCY BUDGET. ptxas sets an instruction's stall count to the producer's latency minus
   the instructions it placed between producer and first consumer (Huerta et al. 2025, section 4), so a dependence is
   hidden only by what sits between its ends in the SASS, never by anything in the source.
2. ORDER BY DEPENDENCY. There is no scheduling knob (nvcc's guide) and no supported ordering; the one
   sanctioned device is a data dependency, one primitive in a common header (`ops::after`, [atoms](atoms.md)). No fence for ordering (it orders memory
   operations and costs run time), no clock trick; `asm volatile` orders nothing below ptxas.
3. LOADS FIRST, ALL OF THEM, THEN THE ARITHMETIC ON THEM. The canonical hand schedule spaces the loads and pushes the
   stores down (Gray's SGEMM); a good attention kernel keeps about eight instructions between an `ldmatrix` and its
   consumer, a bad one one or two, the cause being register pressure. Eight is that kernel's distance, no standard: the
   distance a kernel needs is the load's latency with the whole kernel's traffic running over the warp's issue interval
   (the pipelining guide, the steady state).
4. REGISTERS ARE THE PIPELINING BUDGET. Allocation is in eights a thread against a scheduler's register partition, so
   the warps a scheduler a count buys is arithmetic; a component states its live-register cost.
5. CONTROL BITS ARE THE COMPILER'S. ptxas schedules the interleave itself; nothing below ptxas is patched unless a
   reading shows the order right and only the bits wrong, and then as a measured artifact under the same gate.
6. A KERNEL'S SASS DEPENDS ON ITS TRANSLATION-UNIT NEIGHBOURS: byte-identity is a claim about a partition, not a body;
   one arm a unit makes each body canonical.

## A step is one block

A step's body is one basic block: ptxas schedules within a block and does not speculate a memory operation, so
`in ? load : 0`, `if (lane) atomic` and a predicated atomic in inline assembly each compile to a branch with a
convergence barrier, and a run-time `switch` selecting register-resident state, or an `if` around a prefetch, splits the
block between the next step's loads and this step's MMAs.

1. No branch between a stage's prefetch and its MMAs, nor around its adds. A padded entry is made safe -- its slot a
   real row, its value masked to zero -- never skipped by a branch.
2. A lane-conditional side effect is a masked value: never an `if` around a load, store or atomic, and never a
   predicated memory operation (ptxas turns those into branches too).
3. Register-resident state is indexed only at compile time: the loop over the indexing dimension is unrolled; never a
   run-time `switch` to select registers.
4. A register ring of depth D lives at fixed registers: its stages are unrolled by D (or the whole sequence, when its
   length is compile-time); never rotated by copies in a rolled loop.
5. The outer dynamic loop is `#pragma unroll 1` and its body is the unrolled stages: a remainder is padded to the ring
   period with a masked step, or peeled outside the steady-state block.
6. An interleave is a property of the SASS: read it there, never from the source.

Each kernel's `:check` refuses a convergence barrier or a forward conditional branch in the innermost loop that issues
MMAs, on every function of every build ([ptxas signatures](ptxas-signatures.md#a-branch-inside-a-step)).

## <a id="a-block-bounds-the-schedule"></a>A block bounds the schedule

ptxas schedules inside a basic block and nothing bounds how far it runs ahead there. In a long straight-line block of a
role at its register line -- a state's load or store, a unit of work after a unit -- it issues the dependent chain first and
leaves what hangs off it for later: a store is sunk past the units behind it, a conversion is deferred behind the loads of
the units ahead, an address or a constant of every unit is formed at the block's top, and each waits in a register until
none is left; then it spills. An ordering chain (`ops::after`) holds only what is on the chain: a sibling value off it
is still deferred, and a store never is on it.

1. A UNIT OF WORK IS A BLOCK OF ITS OWN where the role is at its line: a loop of one trip whose count the compiler cannot
   see through (`ops::once`, made the warp's by `ops::warp_uniform` and formed once a role, so the branch is uniform and
   no shuffle inside loses convergence), `#pragma unroll 1`. What is live across a unit's end is what the source keeps;
   inside it ptxas issues the unit's loads together, which is the order wanted (loads first, then the arithmetic). Its
   price is a taken branch a unit (warpline's `branch.taken`: a uniform branch taken every step slows a warp alone on its sub-core and is hidden at four warps a sub-core).
2. A UNIT'S ADDRESSES ARE CONSTANTS PAST ONE BASE: the base formed once a unit through the address atom, each access a
   compile-time offset from it, so the access is the instruction's own immediate and holds no address register. An
   offset added before the widening is an address of its own a access.
3. A LOOP'S TEST IS WRITTEN AGAINST WHAT CHANGES A TRIP: `first < count - place`, never `place + first < count`, whose
   left side is the call's and is formed for every place ahead of the loop and held.

## <a id="held-operands"></a>A memory operation holds the registers it reads

Read off the carry's supply (its per-instruction profile, 2026-12-07: the unstamped arm at the design cell, the supply's
value-copy trip of 40 instructions). AN INSTRUCTION THAT WRITES A REGISTER AN IN-FLIGHT MEMORY OPERATION STILL READS WAITS FOR
THAT OPERATION: the address pair of a `cp.async` (`LDGSTS ... desc[UR][R2.64]`), its shared destination, a shared store's
address and its data. The profiler files the wait under the operation's scoreboard -- `long_sb` behind a copy from global
memory, `short_sb` behind a shared store -- at the WRITER, not at the memory operation. In that trip the four copies' sources
were each formed in the one register pair the copy before it read, so each `IMAD.WIDE` stood about 13 cycles behind the copy
above it and the four chains ran one after another, whatever the source's batching; a pointer advanced right after the copy or
the store that read it (`to += ...`, `at += 2`) stood the same way.

THE SOURCE'S ORDER DOES NOT MOVE IT. Forming a trip's four sources in four variables before its four copies (an array over
an unrolled inner loop), two routing planes a trip at the trip's own addresses, and four tokens before their four stores
were each built and measured (2026-12-07): the value loop's SASS was instruction for instruction the same -- ptxas sank
each source back to its copy, into the same register pair -- the stores' time did not move, the routing step grew from
607 to 994 cycles a slot, and the kernel's time from 610.5 to 675.6 us. The change was taken out. This is [the
compiler's scheduling](#the-compilers-scheduling) again: there is no ordering knob, and the registers are its budget
(the supply's warps hold 56 registers across their loop of the 64 they have). What does move it is not settled here.

READ IT IN THE PROFILE, NEVER IN THE SOURCE (`:inspect.counters`, the kernel's source page joined to its listing): a register
write whose samples are `long_sb` or `short_sb`, with no load feeding it, right behind a memory operation that reads that
register.

## <a id="one-warp-first"></a>A warp that stalls is fixed in the warp

Blake (2026-12-07): "more warps is generally not any different from just making an individual warp execute better".
A warp issues at most what its sub-core's pipes take (an integer instruction every two cycles, a float one nearly every cycle:
warpline's `issue.placed` rows of the card), and what keeps a warp under that is its own dependences --
a consumer too close behind its producer (`wait`), a value fed from memory (`long_sb`, `short_sb`), a register a memory
operation still holds ([above](#held-operands)), a spill. A second warp doing the same work has the same dependences: it
buys what interleaving independent chains inside the one warp buys, at a warp's registers and a role's place in the CTA
for each, and it hides the cause. So a slow role is first read by instruction (its issuing share, its stalls by line) and
made to issue; warps are added for work that is independent at the algorithm's level and still over the role's budget
when its one warp issues. The record: the supply at the design cell issued a quarter of its samples with no memory queue
ever full, and the cause was in its chains.

## <a id="a-role-a-chain"></a>A role needs a reason

The default is to interleave inside the warps a kernel has. Work goes on warps of its own for one of three reasons, which
the kernel's implementation spec names for each role ([`rules/kernels/roles.md`](../rules/kernels/roles.md)):

- A HARDWARE CONSTRAINT: the other warps cannot do the work or cannot hold it (an instruction one thread must issue,
  memory only certain warps reach, registers a thread does not have).
- AN INDEPENDENT CHAIN OF IRREGULAR WORK: neither chain's waits follow from the other's progress, so on one warp each
  would wait behind the other, and no static order of their instructions removes that.
- CODE THE COMPILER CANNOT KEEP CLEAN IN ONE WARP: merging would push a hot loop past its registers or out of its
  straight-line form, stated with what was seen (a spill, a listing).

Work is REGULAR where its shape and its timing are both known before its loop starts: the count, the order and the
addresses are fixed, and each result arrives after a latency the hardware fixes (register arithmetic, a shared-memory
load). It is IRREGULAR where either is decided during the pass: its shape (a trip count that is a list's length, an
address that is a loaded index) or its timing (a load or a copy from global memory, a reduction the L2 serves, an arrival
another role or an engine sets). A fixed distance hides a fixed latency and nothing hides a wait of unknown length: the
warp waits, and everything behind it in that warp waits with it. To place a piece of work:

- The regular work of a chain goes between that chain's dependent steps, in the same warp: the loads of the item after,
  the stores of the item before, the address arithmetic. This is the interleaving the sections above describe, and it is
  deterministic because nothing in it waits on the chain's data.
- Regular work is by itself no reason for a role. It rides in a chain that reaches its data, a fixed share of it between
  that chain's steps, and what is left runs in a counted loop while the chain has nothing ready. It gets warps of its own
  only for a hardware constraint or for the compiler's sake.
- Where a piece of work's pace is set outside the warp (a store another CTA takes, a global reduction), it is issued no
  faster than that pace, so the warp never waits on it with other work ready.

More warps on one chain are still the last resort ([above](#one-warp-first)): a chain that issues badly is fixed by
instruction. The decide and burst tiers (Decide coarsely, burst statically, below) are the same division inside one
phase, the decision the irregular part and the burst the regular one.

## <a id="a-loop-a-level"></a>A step's graph is run a loop a level

Blake (2026-12-08): "its about how to generically execute a DAG. if the 'loop step' has parts that depend on each other, they
need to be in different loops. otherwise, they can share one"; "the work that is needed is executed, and you dont ever block
future work on a loop step that it doesnt depend on (e.g. if you bundle 5 'nodes' into one loop, it shouldnt be one slow node
blocks the dependencies of the remaining 4)".

A loop's step is a graph of operations an item: a token's index loaded, its address formed from the index, its copy issued
at the address. Written as one loop over the items, each item's chain is issued link by link, and every link waits out the
one before it (`short_sb` behind a shared load, `wait` behind an integer result). Two rules run it:

- PARTS THAT DEPEND ON EACH OTHER ARE DIFFERENT LOOPS: the graph's levels in order, each one burst over N items, so every
  instruction of a burst is ready when it issues. Parts of one level that do not depend on each other share its loop,
  whatever pipes they use.
- NOTHING WAITS ON WHAT IT DOES NOT DEPEND ON: a loop's boundary holds back only what needs its results. The next batch's
  first level (its loads) depends on nothing of this batch, so it is issued under this batch's later levels, not after them;
  a slow node of a level does not hold the dependents of the level's other nodes.

No pipe is kept full for its own sake. The time is bounded by the pipe with the most work for its rate (the floor,
[floors](floors.md)) and by the graph's longest chain; filling another pipe earlier only moves its idle time later, at the cost
of loops of uneven counts. What crosses a level's boundary is held for all N items at once (N addresses between forming and
copying), counted in the role's budget ([registers](registers.md)).

ptxas schedules by its own model and folds levels back together: a level's first instruction is ordered behind the level
before it by a data dependency (`ops::after_formed`, `ops::after_values`), never by source order alone
([above](#held-operands)). The decide and burst tiers below are this rule for a phase that issues MMAs.

## <a id="do-and-dont"></a>Do and don't

A CHAIN AN ITEM against A LOOP A LEVEL. Each item's load, product and store one after another makes every link wait out
the one before it; the levels as loops make every instruction of a burst ready when it issues.

```cpp
// don't: an item's whole chain, item by item
for (int i = 0; i < n; ++i) {
  const auto index = load(list + i);
  const auto address = base + index * stride;
  copy(slot + i, address);
}
// do: a level a loop over the batch
static_for<N>([&](auto i) { index[i] = load(list + i); });
static_for<N>([&](auto i) { address[i] = base + index[i] * stride; });
static_for<N>([&](auto i) { copy(slot + i, address[i]); });
```

A WAIT RIGHT BEHIND ITS ISSUE against WORK UNDER THE STEP. What does not depend on a step's result is placed between its
issue and its wait.

```cpp
// don't: the step waited at once, then work that never needed it
issue_step(accumulators, operand);
wait_steps();
mass += sum_of(operand);
// do: the same work under the step
issue_step(accumulators, operand);
mass += sum_of(operand);
wait_steps();
```

A STAGE START TO FINISH against THE NEXT STAGE'S LOADS UNDER THIS ONE'S WORK. The next batch's first level depends on
nothing of this batch.

```cpp
// don't: each batch loaded, worked and stored before the next is touched
for (batch) { words = load(batch); work(words); store(batch); }
// do: the next batch's loads asked under this batch's work
auto next = load(first);
for (batch) { const auto words = next; next = load(batch + 1); work(words); store(batch); }
```

WHAT THE TOOLCHAIN REFUSES: a tensor step left open across a join of branches (a branch a block of accumulators, a loop's
back edge) is one the assembler serializes (ptxas's C7515), so a step's stage closes before the join and the work that overlaps it is the
work placed under it inside the branch. What a stage ahead holds in registers is counted before it is written
([registers](registers.md)): a stage a role's line cannot hold is not staged.

## Decide coarsely, burst statically

A phase that issues MMAs is split in the source into a DECIDE tier (everything data-dependent, run at a boundary into a
list and a count) and a BURST tier (a counted loop over the list with no vote, wait or data branch inside it). Where the
tensor step, the copies and the barriers are asynchronous the split is the hardware's: producer warps decide and stage, a
consumer issues. Sparsity is a shorter list, never a skip; a decision needed mid-way is two loops with the decision
between them; the list is built by the lanes at once, never by a serial scan. `tools/lint/burst_tier.py` holds the
source side: a function marked `//: @burst` holds no vote, warp sync, shared-memory barrier, rendezvous, `while`,
non-`constexpr` `if` or `#pragma unroll 1`. Precedent: CUTLASS's tile scheduler against its collective mainloop;
FlashAttention-2's unrolled, branch-free KV loop with masking by predication; ThunderKittens' producer and consumer
warpgroups.

## What ptxas adds, prevented at the source

- A lane's constants are held in registers (an empty `asm volatile`, the value in and out); ptxas otherwise re-derives
  them from `S2R` at every use.
- Every branch on loaded data is a vote (`__any_sync`), so ptxas sees it warp-uniform and puts no convergence barrier
  around the collectives it guards; a loop whose trip count is data is bottom-tested on a vote, its entry test outside.
- A prefetch is issued unconditionally into a pad past the last window, never under a guard; data a few lanes need
  travels inside what every lane copies.
- Inside any loop, no loop sits inside a lane-divergent region and no exit tests a value read from shared memory without
  a vote: ptxas then cannot prove the warp converged at the enclosing back-edge, and every collective of the body
  compiles guarded.
- An address is a base plus a compile-time offset: the base computed once at its level, each access an immediate or one
  add; a swizzle folded into the base or applied by one XOR with a lane constant. Padding is routed by a base, once: a
  pad token's base is the lane's dummy row.
- An fp32-to-integer conversion is one FFMA adding 1.5 x 2^23 (the rounded integer in the low bits), a pair packed by
  one PRMT; a conversion-unit instruction in a step is declared (`step_conversion`) where a measurement on the card
  puts it ahead of the float-pipe form.
- One large body instantiated for several variants is outlined into a subroutine and spills; one body with the variant
  a run-time value, its register chosen by a select (`hsel ? y[j][2] : y[j][0]`, never an index), stays one copy.
