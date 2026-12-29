# Building a kernel's components

How a kernel's components are stated before code, composed, checked against the build and the run, and corrected. The
rules are [`rules/kernels/instruction-budget.md`](../rules/kernels/instruction-budget.md) and
[`rules/kernels/development-order.md`](../rules/kernels/development-order.md). A component's line is stated before code beside
the kernel's graph ([process](../rules/kernels/process.md#the-dag-first)) and read against the compiled kernel's instruction
stream, which warpline prices against its hardware facts ([floors](floors.md#how-a-run-becomes-a-floor)), never stored as
measured prices.

## Components and the skeleton

A component is a complete piece of the kernel that can be built and timed with the other pieces stubbed.
In the carry, the scheduler, fold and readout are components. One component can span several warp roles and
many `@region` markers. The markers attribute work within the component. For example, publication preserves the state needed by readers before the fold updates it.

Before writing code, state the tensor work at the card's MMA rate, bytes at each stream's rate and chain depth at
the chosen prefetch distance. Derive instruction counts by class from the design. Name the warps that do the work
and how often they do it. Name each warp's independent work and charge any replicated setup.

Build the skeleton with all signatures, shared-memory allocations and hand-offs in place. Each stub does the
cheapest work that keeps the shape correct, such as a zero fold or a pass-through head. Predict the time of
the next complete component, time it in that skeleton, then time it with its predecessors. Use its regions to
compare its counts with the ideal and its time with the execution floor. Record both gaps for sparse
and dense cells before adding a component or tuning across phases. Apply the
[decision rule](../rules/kernels/development-order.md#moving-on) to open performance gaps.

## Stating a component

1. Name the kernel's PHASES as its source does: each phase a `//:` heading in the kernel body (a device function is its
   own phase), so the stated lines and the code share one outline.
2. Each phase's TRIPS per unit of work on each cell, from the kernel's spec -- a lane-divergent loop at the warp's
   longest lane, never the mean.
3. Each trip's instructions by warpline's opcode classes (`warpline.checker.model.INSTRUCTION_CLASSES`: tensor, shared
   load, shared store, shared atomic, global, shuffle, pack, conversion unit, float, select/compare, integer/address,
   control), read from a build's SASS where the form is new (`bazel run @warpline//:cli -- manifest <binary> --text
   --kernel REGEX`, or the library's SASS, `bazel build //:listing --output_groups=+sass`, read by warpline's `cfg`, `chain` and `sass_diff` views (`@warpline//:cfg`, `@warpline//:chain`, `@warpline//:sass_diff`)).
4. The line is trips x instructions by class, per step plus each per-digit and per-window cost over the steps it
   amortizes across, stated with the component's wavefronts and its peak live registers before the code.
5. Bind reusable fields at the longest profitable lifetime within the
   [register budget](registers.md#budgeted-per-phase). For example, each carry rank can decode
   its own instruction fields from a shared page. Compare those repeated instructions with
   a shared decode, extra stores and loads, extended slot lifetimes and the wait for publication.
   Charge the winning method over the full path. Check that only the designated workers publish
   results and release credits.

## From a scheduled item to an issue group

Write a lane's program through its last local use. Mark where another lane, a collective operation or
a hardware restriction first needs the result. For each scheduled instruction, separate the work that
occurs at each frequency.

| Frequency | What to account for |
|---|---|
| Instruction | Snapshot the fields the role reads. Resolve fixed geometry, destinations and strides. |
| Repetition | Advance references and apply first and last flags only on the specified iterations. |
| Input item | Load each ID and derive its reusable address terms. State which consumers need them. |
| Hardware request | Form the final operands, including any moves to uniform registers. |
| Completion group | Count readiness, issue, commit and the last read that permits each overwrite. |

Trace a partial batch as well as a full one. Count parallel setup once per warp trip and a serialized
loop once per live request. Time the role with a fixed amount of work. Hold the storage budget fixed
when comparing batch widths, then hold batch width fixed when measuring the benefit of another stage.
Compare independent warp progress, preparation of a later batch in registers and transfers in flight
separately. A pipeline can overlap all three while still competing for instruction issue and memory
bandwidth. A consumer that waits for a later operand before releasing the current one can stall its
own producer.

In carry, distinguish the writer packet, the physical leaf fragment and the set of copies needed by
the packet. A lane can prepare four token positions across levels while a single thread issues a
whole packet. A value loader can instead keep a channel slice for the transpose. For expansion, test
reuse of a token's outside factors only across leaves that keep those coordinates fixed. At reduction,
count the tag lookup once per owned vector and preserve the single contribution of mass. The same
analysis applies to the scheduler's list cursor and to state capture before overwrite.

## Checking it

A kernel's REGIONS attribute a launch's executed instructions and stall samples to its components (its `:inspect`,
[floors](floors.md#a-kernels-measurements): warpline groups the profiler's SourceCounters of each launch by the `@region` markers
of the kernel's source, through the library's line listing), so a miss against a stated line's counts is a component and a form rather than a total; the library builds
carry `-lineinfo`, and an inlined helper's instructions land on its own file's lines. Every entry is classified: (a) inherent, the design's own cost near its floor; (b) the mechanism right
and its implementation above its floor -- fix to the floor; (c) work the cell does not need. Instruction counts never
stand alone: time, IPC and stall reasons go beside them ([measuring](measuring.md)). Every run prints warpline's
standard counters (`warpline.floor.metrics()`): instructions by pipe, shared traffic by kind, L2 sectors, each pipe's
busy share and the stall reasons; a kernel over 1.3x its floor names the stall that holds it. A free-running CTA is timed
by its span against the busiest scheduler over all windows.

## Correcting it

A restated line names the form or count that was wrong in the commit that reads it. Operations get counted where
instructions are paid: a `redux.sync`'s move back from a uniform register, a run-time-indexed counter as a
compare-select-add a word, both sides of a lane-dependent select.

## Forms

The cheapest known form for recurring jobs; a component's stated line names the form it uses, or why it departs.

| job | the form |
|---|---|
| a maximum over values held in different units (scaled exponents) | integer keys: the fp32 bits plus the unit's shift in the exponent field, compared as integers |
| a reduction across warps into a slot an item | one shared atomic (max, add) a lane at the item's slot, then one wide load of a lane's slots |
| an address at every access of a level | a base held for the level plus compile-time offsets; a lane's constants held (an empty `asm volatile`) |
| a lane's several words into shared memory | the widest store the layout allows |
| a stream's per-step scalars | in the record riding the stage copy, read lane-ready |
| fp32 to integer | one FFMA adding 1.5 x 2^23, a pair packed by one PRMT |
| an accumulation into shared memory from many lanes | the 32-bit integer `red.shared.add` |
| a branch on loaded data around collectives | a vote (`__any_sync`), a loop bottom-tested on it |
| a value every lane needs from a warp reduction | `__reduce_*_sync` |
| an output row summed into global memory | one atomic add of the row's whole 128-byte line, from warps that do nothing else |

How a job is written, and what ptxas does with the other form (each read off a build's SASS, notices or checker):

| the job | written this way | the other way, ptxas |
|---|---|---|
| a choice between two loads into the same registers | one load whose arguments are selected (`last ? next : cur`) | a branch with a load in each arm, both arms' address arithmetic and a convergence barrier |
| a load a lane may not need (`cond ? load(a) : 0`) | the load unconditional at an address inside its object, its value selected | a branch around the load and a convergence region |
| a word only one lane need store | every lane stores the same word to the same place | a branch and a convergence region around the store |
| a predicated store or copy whose address only live lanes need | the address formed unconditionally, the instruction unpredicated where its dead form is harmless (a `cp.async` reading nothing and zero-filling) | the address formed under the predicate and a branch around both, even from `@p` in inline assembly |
| a loop bounded by a kernel argument read through a register index | unrolled to the bound's static maximum, an iteration past the argument dropped | a convergence region around the loop |
| a loop over a CTA's sums bounded by the warp's own index | unrolled over the CTA's static trips, predicated | a convergence region a loop, and a stack frame |
| a value a lane derives once and uses every trip | held: an empty `asm volatile` hides its derivation | rematerialized from `S2R` at every use |
| a role's order around a global load | the loads issued, then the role's arithmetic and stores, then the loaded values' use | the use straight after the issue holds the warp for the load's latency (`load_in_trip`) |
