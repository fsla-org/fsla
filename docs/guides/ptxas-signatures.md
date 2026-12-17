# ptxas signatures and a kernel's check

What a kernel's compiled-code check reads, the cause behind each signature, and how a kernel declares what it
keeps. The rule is [`rules/kernels/linting.md`](../rules/kernels/linting.md).

## The check

A kernel's compiled code is checked beside the kernel, by its `kernel_checks` (`bazel/checks.bzl`, in the kernel's
BUILD.bazel): warpline's check of THE KERNEL'S OWN UNITS -- its arm family's arms as the library links them, and its package's
hand units -- in two halves: the checker's MANIFEST of them, once a built architecture (`bazel/private/checks.bzl`'s
`kernel_check`, warpline's `warpline_check_actions`: every rule of its registry on every function, and the units' ptxas notices
counted under the notice ledger's rules), then its COMPARISON with the declarations the kernel's arguments generate, a TEST
(`//csrc/fsla/src/<kernel>:check`, warpline's `warpline_compare_test`, [`build-graph.md`](build-graph.md#gates)). `bazel test
//csrc/fsla/src/<kernel>/...` runs it with the kernel's `:lint`. The library builds whatever the checker finds, so a kernel is
measured while a rule is red; a refusal fails the test, and so the gate (`bazel test --config=gate //...`) and a landing,
printing it: the kernel, the rule, the count found and declared, the declaration's reason or `undeclared`, the sites and the fix
(the finding's own: each of warpline's rules carries its cause and its fix). THE SUMMARY is printed pass or fail: `:check.txt`'s action (warpline's
`compare --summary`) prints a line an arm -- its registers, its stack bytes, each rule it has a finding of or an allowance names
as its count of what is allowed, each bound -- whenever it runs, and the file stays to read when the build is cached; the test's
log opens with the same lines. The rules, their counts and the one judgment (`warpline.declare.compare`) are warpline's; fsla's
are the declarations and the notice ledger. The library's own static manifest (`warpline-manifest/1`: every
kernel's instructions, registers, stack, shared bytes, barriers, steps and loops, every rule's count and sites) is
`//:static_manifest` (the tree's own library's: every arm, a kernel's stamped arm among them), its figures, judged by nothing,
data a store keeps beside a run. The library's checks test closed-world rule 2: `cuobjdump --list-ptx` lists no PTX image. The
library's SASS as text is warpline's (`bazel build //:listing --output_groups=+sass`), so a SASS diff of two commits is two
builds and `diff`; whether two builds hold the same code is their manifests' `code` ([`census.md`](census.md#the-same-code)).

| signature | the checker's rule |
|---|---|
| a nonzero stack frame, the `LDL`/`STL` beside it | `stack_memory` |
| a call into a convergence subroutine a converged warp executes | `convergence_call` |
| a predicated step | `step_predicated` |
| a convergence barrier or forward conditional branch in a loop of steps | `step_branches` |
| the conversion unit in a loop of steps | `step_conversion` |
| global memory other than a staging copy in a loop of steps | `step_global` |
| static instructions a step over a declared ceiling | `step_density` |
| the toolkit's notices (a spill, a serialized step, ...) | the notice ledger's rows (`register_spill`, `mma_serialized`, ...) |
| a 64-bit address formed in parts, a waterfall on a barrier reduction's result, uniform moves, a zero-fill with a computed size, a scoreboard shared by independent loads, a load rewriting an outstanding load's register, a test formed at its branch, a tensor-memory load waiting for an earlier group, an election loop round a tensor command, a value copied round a loop's back edge, a zero no path reads, a pair scaled by two multiplies, a copy's predicate rebuilt from its size, a flushing reduction | the lowering figures (`address_unfused`, `uniform_waterfall`, `uniform_moves`, `copy_zero_fill`, `scoreboard_shared`, `load_write_after_write`, `test_branch_stall`, `tmem_load_waits`, `tensor_election_in_loop`, `back_edge_transfers`, `zero_in_loop`, `paired_scale`, `copy_predicate_rebuilt`, `reduction_ftz`) |

and the rules over loops and loads (`load_in_trip`, `load_behind_load`, `loop_convergence`, `loop_held`) and over steps
(`step_work`, `step_port`, `step_rolled`, `step_serialized`, `accumulator_moved`, `wait_all_with_work`, `store_reload`,
`store_unfenced`, `wait_after_issue`, `clock_uniform`). A function's size and a loop's longest step-free run are figures,
bounds once a declaration names one.

## The causes

- LOCAL MEMORY (`LDL`/`STL`, a stack frame): a run-time index into a register array or a struct member array; a
  `constexpr` helper with a run-time argument; a capturing lambda that was not inlined. Static indices only,
  compile-time arguments to constexpr helpers, lambdas only where inlining is verified ([registers](registers.md)).
- A CONVERGENCE SUBROUTINE (`CALL.REL.NOINC $__internal_*`): ptxas outlines a collective it cannot prove convergent --
  under a branch on a loaded value, after a loop whose trip count it cannot prove uniform, inside a lambda with an early
  `return`. This ptxas emits the inline collective for a converged warp and reaches the subroutine only through a
  `BRA.DIV` into a fallback block or past a `BRA.CONV`, so a guarded call is cold code; the checker counts only an unguarded
  call. Control a branch around collectives reads belongs in the uniform datapath (kernel parameters indexed by block
  index, constants); a data-dependent loop exits on a vote. Two further causes: an OUTLINED LAMBDA (past the inliner's
  threshold its by-reference captures go to memory and every collective inside becomes a call -- read the
  `CALL.REL.NOINC` targets' names; a large body dispatches through force-inlined frames, `uniform_switch`), and a LOOP
  BOUNDED BY A PER-THREAD VALUE with shuffles inside, after which ptxas loses convergence for the rest of the enclosing
  loop (take the bound from lane 0 by a shuffle).
- IF-CONVERSION (`@P HMMA`, or a pair body whose non-tensor count equals its `if`-guarded block's): a warp-uniform `if`
  is predicated, not branched, and runs predicated-off on every other warp. A one-trip `for` (`#pragma unroll 1`) forces
  the branch; better, keep dealt or optional work out of step bodies.
- THE PREDICATED CHAIN (BSSY/BSYNC per item in an unrolled loop where every item is live): a straight-line block when all
  items are live, a jump table (`BRX`) when one is, selected by a uniform test.
- A BRANCH INSIDE A STEP (`step_branches`): see below.
- UNCOALESCED COPIES: a warp's copy tasks mapped so its lanes touch different rows make one request a copy; tasks are
  contiguous across a warp's lanes, read by `l1tex__t_requests` a sector.
- ISSUE-BOUND STEPS: instructions executed an MMA above what the card's issue rate leaves beside its tensor pipe at the
  design's warps a scheduler; the kernel's regions say which component.

## A branch inside a step

`step_branches` counts, in each innermost loop that holds steps, the convergence barriers and the forward conditional
branches: each ends ptxas's scheduling block inside the step ([ilp](ilp.md#a-step-is-one-block)). One shape is not
counted, the loop's exit laid out as its LATCH: a forward conditional branch out of the loop followed by nothing but
unpredicated register copies (`MOV`, `IMAD.MOV`) and an unconditional back-edge. ptxas lays a loop out so when its exit
is not the fall-through; the copies are carried values it did not coalesce, moved on the back path only, and the shape
costs one issued branch a trip. Other work between the exit and the back-edge, a predicated copy, a branch back into the
loop or a conditional back-edge still counts.

## Lowering figures

Fourteen rules count what ptxas emits for a PTX form it cannot lower better. Each is a figure: a count a region (the innermost
loop that holds the sites, or the code outside every loop) with a note naming the cause and the fix, refused only above a bound
a declaration states, never undeclared. A guarded `red.global` that ptxas branches around is counted by `branch_around_access`
in the same way.

- `address_unfused`: a 64-bit address formed in parts (`IMAD.WIDE` into a carry add, `LEA` with `LEA.HI.X`). `mad.wide.u32` is
  not fused with its addend, and a pointer packed from two 32-bit halves at its use is no register pair. Keep each 64-bit
  quantity in one `.reg .b64` and form an address as `mul.wide.u32` then `add.s64`: one `IMAD.WIDE.U32` with the base as its
  addend. A wide product shifted onto a base (`base + row * stride` on a `T*` with a 64-bit index: `shl.b64` after the multiply)
  is the same figure, `LEA` with `LEA.HI.X` over the product's pair; multiply by the stride in bytes, made once before the loop.
- `uniform_waterfall`: a loop closed by `BRA.U.ANY` (its `R2UR` takes one distinct value of a per-thread register at a time),
  or a convergence region whose branch is taken on a barrier reduction's result or a register several definitions reach. The
  reduction's result is the same for every thread but ptxas does not take it as uniform, and one PTX register reused for a
  per-lane value and a uniform one has mixed definitions. Pass the result through `vote.sync.any.pred` before a branch or a
  loop-carried value reads it, and give each value its own PTX register.
- `uniform_moves`: the `UMOV`s an innermost loop executes a trip, from many uniform tuples live at once (descriptor pairs and
  disable-mask quads held across a burst of `tcgen05.mma`) or a predicated command whose operand pair is rebuilt under its own
  predicate. Hold fewer values and form a descriptor at its use, keep a mask quad the loop reads unchanged in one opaque vector
  (`ld.shared.v4.b32`), and issue a burst's commands under one guard where their predicates allow.
- `copy_zero_fill`: an `LDGSTS` with a per-thread source size and the size's arithmetic under the copy's guard. Under a guard
  the size register keeps its old value where the guard is false, so it is no select of two constants. Select the size
  unguarded (`selp.u32 n, 16, 0, p`) and guard the copy alone.
- `scoreboard_shared`: a reader in a loop that waits on a scoreboard barrier for loads it does not read, issued after its own, or
  the first wait of a trip draining the loads of the trip before (the loop's head drain). ptxas assigns the barriers by the loop
  body's block structure. In a loop of one basic block it gives two load groups two barriers and lets one stay in flight across
  the back edge; once the body has internal control flow (a branch around a reader, an mbarrier's try-wait spin loop) it puts
  every load read in another block on one barrier and drains it at the loop's head, and register names, load order and the
  number in flight do not split it. With more groups in flight than it keeps apart, it gives two groups one barrier in a single
  block too. Carry the prefetch on `cp.async` (its copy group's wait, `cp.async.wait_group N`, lowers to `DEPBAR.LE SB0`, the one
  partial wait) or a tensor-map copy that an mbarrier tracks, which takes no warp scoreboard; else make the loop body one basic
  block, or form a bank's first reader before the next bank's loads are issued.
- `load_write_after_write`: a load whose destination is the destination of an earlier load still in flight, so it waits on that
  load's scoreboard barrier before it issues. The usual cause is a load predicated off on the path that leaves a loop
  (`@!%last ld.global`, on the exit trip, with no reader after it) into a register a load after the loop writes again: the
  assembler cannot know the predicated load issued nothing. Give each load its own PTX register, one no load in flight writes,
  and branch out before a load that only a trip which reads it needs, so it is issued on that trip alone.
- `test_branch_stall`: a conditional branch in a loop whose test is formed by the instruction just before it, which stalls the
  test's full latency (nine cycles for a uniform test, thirteen for a per-lane test or a vote) with nothing else to issue. A predicate register reused
  for several tests also keeps the assembler from making a later test uniform. Form each test a block early, among earlier work,
  in a predicate register of its own (`setp.ne.u32 %p0, ..; setp.eq.u32 %p1, ..;` before the first branch), so each branch issues
  on a value already made (a stall of one or two cycles). A barrier probe's vote has no earlier value: probe earlier, or pair the probe with an
  earlier one.
- `tmem_load_waits`: a `tcgen05.ld` that waits for an earlier `tcgen05.ld` group, the `tcgen05.wait::ld` between two groups one
  wait could serve. The wait is no instruction: the assembler marks a group's last load with a scoreboard barrier and hangs the
  wait on the next group's first load, even where it renames that group's registers. Issue the groups one wait serves together,
  each into registers of its own, then one `tcgen05.wait::ld.sync.aligned` before their first reader; never wait between groups
  to reuse their registers.
- `tensor_election_in_loop`: an `ELECT` loop (`ELECT`, the command, `PLOP3`, `BRA.U.ANY` back) round a tensor command (`UTCHMMA`,
  `UTCBAR`) issued under a per-thread predicate such as `threadIdx.x % 32 == 0`, which the assembler cannot prove one lane holds:
  it elects one lane, issues, retires it and goes round again, a serial path for each command. Elect once at the role's entry
  (`elect.sync` into a predicate the role keeps) and issue each command under it and its own test.
- `back_edge_transfers`: a run of four or more register moves ending at a loop's back edge, a value carried from one trip to the
  next in the registers the next trip reads (`current = next`). Use two banks and unroll the loop by two, each half fetching into
  the bank the other half reads.
- `zero_in_loop`: a zero (`CS2R Rd, SRZ`, a move of zero) that no feasible path reads before writing it, from a value cleared
  before the branch that fills it (`T next{}; if (!last) next = fetch();`) and read past a second test of the same condition.
  Leave the value unset where every path that reads it writes it first, or put the fetch and its use under one test.
- `paired_scale`: a two-word float reduction whose words two scalar `FMUL`s by one factor made, where one `FMUL2` serves. Scale the
  pair by one `mul.rn.f32x2` with the factor twice in a `b64`.
- `copy_predicate_rebuilt`: an `LDGSTS` predicate rebuilt by `ISETP.NE` from a source size selected twice into a register
  (`SEL`), read by nothing else. Pass the copy's predicate as its ignore-source operand and combine the tests where it is made.
- `reduction_ftz`: a float reduction or atomic into memory with `.FTZ` (`red.add.f32` flushes subnormals unless it says
  `.noftz`). Write `red.global.add.noftz.v2.f32`.
- `branch_around_access`: a guarded `red.global` is branched around (`BSSY`, a forward `BRA`, `REDG`, `BSYNC`). Make the
  reduction unguarded: a dead lane's address aliased to a row the warp already adds to and its value an exact zero, with the data
  checked that the zero add changes nothing.

A kernel's mbarriers are figures of the manifest as well: each barrier initialized at a constant shared address carries its
count, its initializations and its arrival sites (`SYNCS.ARRIVE`, `UTCBAR`, `ARRIVES.LDGSTSBAR`), so a kernel declares its
arrivals a phase as a bound and a barrier initialized with another count is refused.

A figure does not say whether its site is hot, whether a value is uniform by design, whether a zero-filled copy's size is truly
partial, or what a scoreboard wait costs; the profile prices those, and a figure becomes a refusal once its cost is priced.

## What fsla's code gives a finding's fix

A finding's fix names the form; these are the forms fsla's own code holds for it.

- `store_unfenced`: fence the shared stores with `publish_fence()` (`csrc/fsla/src/common/atoms/barrier.cuh`) before the arrival
  that hands them to a step's warp.
- `convergence_call`, `loop_convergence`: put a role's index and a loop's bound through `uniform_warp()`
  (`csrc/fsla/src/common/atoms/warp.cuh`); a large body dispatches through `uniform_switch`.
- `clock_uniform`: a lap that must be a thread's count its own is read with `cycles_after(mark)` after a zero the toolkit cannot
  know is one, formed from the thread's index (`csrc/fsla/src/common/atoms/clock.cuh`).
- `step_conversion`: an fp32-to-integer conversion is one FFMA adding 1.5 x 2^23; exp and root go outside the steps through
  `exp2_approx` and `sqrt_approx` (`csrc/fsla/src/common/atoms/math.cuh`).
- `step_global`: a step's operands are staged ahead by `stage_tile` or `stage_run` (`csrc/fsla/src/common/atoms/copy.cuh`), and a
  reduction to global memory is a drain outside the steps.
- `load_in_trip`: issue the load a stage ahead of its use with the ring at fixed registers, `static_for` unrolling it, never
  rotating by copies in a rolled loop ([ilp](ilp.md)).

## Declarations, beside the kernels

A kernel states what it keeps in its `kernel_checks`, the arguments of the check: `allow(rule, count, why, where = {field:
[values]}, arch = ...)` over the arms `where` selects, or `allow(..., kernel = <regex>)` over a hand unit's kernel, and
`bound(figure, why, at_most = ...)` (or `at_least`, `exactly`) on a figure of the manifest. A family's
`csrc/fsla/src/<family>/arms.bzl` holds `<FAMILY>_KERNEL`, the arm's kernel name as the toolkit demangles it with `@<field>@`
for each template argument of the key and `@cc@` for the architecture; the build generates each arm's exact pattern for each
arm and architecture it carries, so nobody writes a kernel regex by hand for an arm.

The kernel's check writes its declarations file from them (`bazel/kernel_declarations.py`): the allowances and the bounds
(the first that names a kernel applies); each arm as a presence (exactly one: the kernel's units carry exactly its declared
arms); each kernel the kernel's sources define (`tools/kernels.py`) as a presence (at least one: a check that cannot see a
kernel has not checked it); `strict` (an allowance of a count no function it names has is refused, so the declarations say
only what is so). An allowance may tighten as well as allow. The tree's probes (`tests/integration/test_sass_gate.py`)
are checked with the same writer, stating the cost each measures.
