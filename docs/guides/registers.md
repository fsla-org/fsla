# Registers

How a kernel's registers are held, budgeted and moved between roles. The rule is
[`rules/kernels/registers.md`](../rules/kernels/registers.md); fragments are [mma](../rules/kernels/mma.md).

## Budgeted per phase

A budget states each component's peak live registers under the allocation the design's warps a scheduler
give. What each loop holds is read with `python -m warpline held <library> --kernel <regex> --lines <listing>` (the
registers live at each loop, by the source line that made them) and the static manifest's `loop_held` figure. A budget
argument cites the peak live at the program point, never the allocation. Allocation is in eights a thread against a
scheduler's register partition, so the warps a scheduler a count buys is arithmetic.

HOLD BY DEFAULT, RELEASE THE CHEAPEST AT THE LINE (Blake, 2026-12-08: "by default hold things, if you hit the line then
start releasing the least important / cheapest ones"). A value a loop reads again is held in a register for as long as it
is read, formed at the lowest frequency that changes it (once a call, a window, a tile). Only where a phase's peak would
pass its role's line are values released, the cheapest first: the one whose re-derivation costs least a window, its cost a
use times its uses. A released value is re-derived at its use (`ops::opaque` keeps ptxas from hoisting it back): its
instructions are in the kernel's instruction stream, which the floor prices ([floors](floors.md)), and the register it
frees is stated in the phase's register budget. The prices are the card's (warpline's facts, never a number kept
here): a value reloaded from shared memory takes a slot of its sub-core's shared-load pipe and stalls what consumes it
(`short_sb`); one recomputed takes its instructions' slots of the integer pipe; one held costs nothing a use. A spill is
never the signal (the kernel's `:check` reds it); the line is.

A THREAD REGISTER HOLDS ONLY WHAT DIFFERS A THREAD. A fact every lane of the warp shares -- a field of the call, the warp's
index, which role or half it is -- is held as the warp's (`ops::warp_uniform`), in the uniform registers, formed at the
role's head before its state fills the thread's; a value formed from all of them and placed in the first load's order
(`ops::after`) keeps their reductions from being sunk behind the state. The lane itself is read again from the
hardware's own register where a later phase needs it (`ops::lanes_below`), never carried across a phase at the line.

THE UNIFORM REGISTERS ARE ONE POOL A FUNCTION (63), every role's. A role that holds a field of its call a register and a
value a level a register takes them from the other roles, whose warp-wide facts are then copied into thread registers
(`IMAD.U32 R, RZ, RZ, UR`) and spilled at their own lines. So a role's facts are PACKED -- a word of its call, a word a
level -- and a fact is read out of its word where it is used, through `ops::opaque`, so the compiler does not hoist the
fields back into registers of their own; what is cheap to form at a slot's close from the call's arguments (a level's
pointers and sizes) is formed there and not held.

## What turns registers into local memory

- A run-time index into a register array or a struct member array (a layout struct indexed by a run-time level); a
  `constexpr` helper called with a run-time argument; a capturing lambda that was not inlined (its `[&]` captures go
  through memory). Static indices only, compile-time arguments to constexpr helpers, lambdas only where inlining is
  verified, a kernel parameter captured by reference `const __grid_constant__`.
- A loop of global accesses at distinct addresses unrolled whole: every access's 64-bit address is formed ahead and held.
  Roll it over its batches (`#pragma unroll 1`), a batch's few accesses unrolled inside.
- Batches alternating two register halves chosen by a rolled loop's index: a run-time index into registers. Roll the
  outer loop in steps of two, the half an unrolled inner index.
- A role's 64-bit clock start held across its span: two registers for the whole span; store the start as it is read.

## Moving registers between roles

`setmaxnreg` moves registers between a CTA's warpgroups: one count a whole warpgroup, first in the role's branch, each
role's whole body in its own branch (whatever follows a join is compiled at the lower count). The first role branch laid
out is compiled at the entry's count whatever count it raises itself to, so a role that raises its count is laid out after
one that lowers its own (the producer's solver warps used no register past the entry's 168 until their branch came second).
The counts sum to what the
kernel enters with, which goes by whole warpgroups. `setmaxnreg` is ignored in a kernel that states no register count at
entry: its `__launch_bounds__` states one, as the build's `-maxrregcount` does. Two counts inside one warpgroup compile
clean and hang the CTA on the device. A trade costs a couple of hundred cycles a warp, once; a state folded before a trade
is read out exactly after it.
