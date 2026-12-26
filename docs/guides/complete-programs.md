# Complete programs: writing a kernel's instruction stream before its source

How a kernel's roles are built from complete instruction-level programs (the rule: [kernels/process](../rules/kernels/process.md#the-complete-program-first)). The carry's Blackwell implementation is the worked example.

## 1. The target

For each role, write the program the role should execute: one listing in SASS form, registers assigned, every
path (empty, partial, repeated and tail cases), every hand-off and wait, and the role's cold entry and exit. Count
its positions per window on the cell's real trace. The target is what the role costs if the compiler adds
nothing; it is a budget, not a forecast.

## 2. Replay

Before any compilation, check the target functionally: a CPU replay of the role's control decisions over a real
cell (its masks, lists and counts) recovers every record the oracle's math expects, and synthetic cases cover the
regimes the trace does not (dense, empty, partial, the widest and narrowest shapes). A functional interpreter of
the target's instructions catches what the replay of counts cannot (a reversed branch, a clobbered register).

## 3. Lowering

Lower the target to PTX with a generator and compile it with the pinned toolchain. Write the PTX the way ptxas
renders well ([ptxas signatures](ptxas-signatures.md#lowering-figures)):
- 64-bit quantities in `.reg .b64`, formed with `mul.wide.u32` + `add.s64` (ptxas fuses that into one
  `IMAD.WIDE.U32`; it does not fuse `mad.wide.u32`, and two 32-bit halves are not even an aligned pair);
- one PTX register per value, never the target's physical register reused for another value (a reused register
  gives ptxas mixed definitions and it loses warp uniformity);
- a value that is warp-uniform by design but not provably so (a barrier reduction's result) passed through
  `vote.sync` before it controls a branch;
- no guard on a statement ptxas cannot predicate: a global reduction is made unguarded (a dead row aliased to a
  live one at zero scale), an async copy's size selected unguarded.

## 4. Compare

Diff the compiled listing against the target with warpline's `sass_diff` (`bazel run @warpline//:sass_diff -- OLD NEW`),
which nets out ptxas's own dummy instructions (the `@!PT` padding and the `NOP`s that are no convergence region's landing)
and reports them on a line of their own. Every difference has a named cause; warpline's lowering figures name the common
ones: `address_unfused` (an unfused wide address), `uniform_waterfall` (a value ptxas cannot prove warp-uniform),
`uniform_moves` (uniform-register pressure), `copy_zero_fill` (a zero-fill synthesis) and `scoreboard_shared` (a scoreboard
shared by independent loads), with `branch_around_access` for a guarded reduction. Fix the lowering or the source until the
compiled count is the target's plus ptxas's dummies, and the kernel's `:check` passes.

### Checking a single-thread burst

A fixed source order does not guarantee a single election. On Blackwell, inspect the back edge around
each tensor transfer. An ELECT followed by register broadcasts, a transfer and BRA.U.ANY can execute
once per participating lane. A lane-number predicate can still produce this loop. A warp join orders
the participating threads but does not move their private operands to the issuer.

For example, let four lanes each prepare four row coordinates for one 16-token packet. Compare giving
each lane the transfer with having one elected lane drain all four requests. In the latter form, compare
shuffling the coordinates with storing one vector per lane in warp-private shared memory. Join before
reading those vectors and before reusing the scratch. The issuer can release coordinates after reading
them even while the copies are in flight. Landing storage has its own completion and last-reader edges.

Locate the election relative to the packet loop. Check whether the compiler loads several coordinate
vectors before their first use, gives successive issues independent uniform-register tuples and waits
before overwriting a tuple still in use. Count the selection loop, address arithmetic, spills and
synchronization in addition to the transfers. Encoded waits show dependencies. Measure exposed stalls
before attributing time to them. Repeat this analysis for contiguous inputs, where computing the start
address directly can remove the entire coordinate handoff.

## 5. Schedule

Model the whole CTA: each role's positions per window, its hand-offs, credits and waits, on the card's facts
(issue ceiling, latencies, pipe rates). It says which role binds and what waits on what. It is a model: it does not
replace the card, and a dependency it does not represent (a shared scoreboard, a bank conflict) is found in the
compiled code, not assumed away.

## 6. Review

Hand the programs, the compiled code, the counts and the model to outside reviewers, implementation level, and
merge their advice. Repeat after each round of changes until a round finds little.

Each round's merged advice ends with the patterns it found that a check could catch in compiled code, each with its
example from the listing. They become warpline figures (a count a region with a note naming the cause and the fix), with
those examples as their tests; a figure becomes a refusal only once its cost is priced.

## 7. Time

Then time the kernel on the card in the normal course, and read its counters against the target: the issue rate
and the stalls are the facts the model assumed.
