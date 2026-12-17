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
printing it: the kernel, the rule, the count found and declared, the declaration's reason or `undeclared`, the sites, the fix
and fsla's note (`bazel/checker_guidance.json`). THE SUMMARY is printed pass or fail: `:check.txt`'s action (warpline's
`compare --summary`) prints a line an arm -- its registers, its stack bytes, each rule it has a finding of or an allowance names
as its count of what is allowed, each bound -- whenever it runs, and the file stays to read when the build is cached; the test's
log opens with the same lines. The rules, their counts and the one judgment (`warpline.declare.compare`) are warpline's; fsla's
are the declarations, the notice ledger and the notes. The library's own static manifest (`warpline-manifest/1`: every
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
| a 64-bit address formed in parts, a waterfall on a barrier reduction's result, uniform moves, a zero-fill with a computed size, a scoreboard shared by independent loads | the lowering figures (`address_unfused`, `uniform_waterfall`, `uniform_moves`, `copy_zero_fill`, `scoreboard_shared`) |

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

Five rules count what ptxas emits for a PTX form it cannot lower better. Each is a figure: a count a region (the innermost
loop that holds the sites, or the code outside every loop) with a note naming the cause and the fix, refused only above a bound
a declaration states, never undeclared. A guarded `red.global` that ptxas branches around is counted by `branch_around_access`
in the same way.

- `address_unfused`: a 64-bit address formed in parts (`IMAD.WIDE` into a carry add, `LEA` with `LEA.HI.X`). `mad.wide.u32` is
  not fused with its addend, and a pointer packed from two 32-bit halves at its use is no register pair. Keep each 64-bit
  quantity in one `.reg .b64` and form an address as `mul.wide.u32` then `add.s64`: one `IMAD.WIDE.U32` with the base as its
  addend.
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
- `scoreboard_shared`: a reader in a loop that waits on a scoreboard barrier for loads it does not read, issued after its own.
  ptxas has six barriers and gives two load groups one when more are in flight. Order the loads and their readers so the waits
  split, or carry the prefetch on `cp.async` or a tensor-map copy that an mbarrier tracks, which takes no warp scoreboard.
- `branch_around_access`: a guarded `red.global` is branched around (`BSSY`, a forward `BRA`, `REDG`, `BSYNC`). Make the
  reduction unguarded: a dead lane's address aliased to a row the warp already adds to and its value an exact zero, with the data
  checked that the zero add changes nothing.

A figure does not say whether its site is hot, whether a value is uniform by design, whether a zero-filled copy's size is truly
partial, or what a scoreboard wait costs; the profile prices those, and a figure becomes a refusal once its cost is priced.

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
only what is so); and the notes. An allowance may tighten as well as allow. The tree's probes (`tests/integration/test_sass_gate.py`)
are checked with the same writer, stating the cost each measures.
