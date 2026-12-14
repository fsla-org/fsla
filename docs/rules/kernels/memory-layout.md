---
id: kernels/memory-layout
rule: As much of a kernel's shared memory as can be is laid out at compile time, in named tiles of fixed allocations sized for the worst case the arm needs; what only run time can decide is a declared run-time tile; every buffer has a named layout whose swizzle is derived from its writers and readers, with a round-trip test, conflict-free by construction, and data stays in registers unless something stages it.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //:named_tiles (a byte tile reinterpreted per role, a tile carved at hand offsets), //:ratchet_gate_gaps (tile_carved_at_run_time: a byte tile handed to a helper or offset by arithmetic, or held by a name and offset by a run-time amount or handed to a function that does, with no `RUN-TIME TILE` declaration beside the kernel; a declaration whose tile is gone or no longer carved at run time is refused as stale), //:ratchet_coverage (`layout`: each kernel's swizzle round-trip test, or its reason); review: that a swizzle is derived from its writers and readers, that a layout's access table is conflict-free by construction (held by review: no tool counts it), and the declared tenants and hand-off barriers of the allocation-not-use ruling (no text names them mechanically)
guide: docs/guides/memory-layout.md
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

A conflict a layout keeps on purpose is named in the kernel's spec with its cost.

## Good

A tenant's layout names its writers and its reader and derives the swizzle from both; a tile whose arrays only the call's data can size is declared beside the kernel with its tenants, what decides each and why it cannot be compile time.

## Bad

A shared buffer indexed with ad-hoc arithmetic, staged through shared memory with no reader that needs it.

## Allocation not use

A named tile is about how shared memory is ALLOCATED, not how it is used: every allocation is fixed and deterministic, known at compile time to fit the descriptor's shared-memory budget. As much of a kernel's shared memory as can be is laid out at compile time: named tiles with fixed allocations, each sized for the worst case the arm needs, the card's scaling applied there and with the matcher, the fit asserted at compile time. A tile may be used by different phases in turn (time-shared tenants), and across launches the same allocation may be addressed differently, as long as its allocation is declared: the tile's one fixed allocation, each tenant, and the barrier of each handoff between tenants are named in the kernel (decode's ring tile: the walk's slots, then the finish's fold rows, handed off at the finish's barriers). Outside a declared run-time tile, no tenant takes another tile's address bare.

What only run time can decide (device data: the carve) may be laid out at run time inside a tile, even one tile of all the shared memory, and that tile is EXPLICITLY DECLARED beside the kernel, in a comment block: `// RUN-TIME TILE <Tag>: TENANTS <each tenant>; DECIDED BY <what places and sizes each>; NOT COMPILE TIME BECAUSE <why>`. `tile_carved_at_run_time` passes a declared tile and refuses an undeclared run-time carve, and refuses a declaration that lacks a part, names no byte tile of its file or names a tile no longer carved at run time. A call whose tenants do not fit the allocation is refused at the seam, never clamped in the kernel. A uniform switch into compiled segments, each laying out its own named tiles, is one lawful way to address faster, not a requirement.

Blake (2026-12-08): "the compile time memory thing is just about compile time allocation, that doesnt mean you cant runtime address in that allocaitron ... each allocation may be reused temporally for different purposes, and across launches maybe even the same allocation may be addressed differenrly at runtime. its juts about compile time guaranteed worst case needed allocations"; "it applies our scaling rules up front to fit the resoures rather than at runtime, alongside the matcher"; "it may be the case that for carry, the allocation is just one tile with the whole smem, and its all decided at runtime, and that would be fine, but that should still be explicitely declared. ultimately, if you need to figure soemthign out at runtime, then thats what is needed and there is no way around it. you can make addressing faster via uniform switching in the kernel into different compiled segments, but ultimately thats just runtime behavior. you should try get as much as you can in the compile time layout, but not force it so much it makes things worse".

Blake (2026-12-02): "the named tile isnt about the way memory is used, its about the way its ALLOCATED. we should have fixed, determinsitic allocations of memory that we know at compile time will fit in the available smem budget of the descriptor".
