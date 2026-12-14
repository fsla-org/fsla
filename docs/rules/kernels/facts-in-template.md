---
id: kernels/facts-in-template
rule: A card's facts reach a kernel as constants of its build and the kernel derives every quantity the card decides; shared memory is the layout's named tiles from the card's whole budget, and what only run time can decide is a declared run-time tile.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //:ratchet_facts_in_template, //:named_tiles, //csrc/fsla:ast_grep, //:ratchet_gate_gaps (literal_in_comparison: a number inline in a comparison or a static_assert; table_by_card: a fact chosen by the compute capability; tile_carved_at_run_time: run-time offset arithmetic on a tile that is not declared a run-time tile); review: the host computing the grid from its own copy of a rule
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

What run-time values decide is a case of the kernel's uniform switch; the host decides none of it. A literal stays only where the hardware fixes it, as the declaration's closed-world bound, or as an encoding.

## Good

A tenant's rows come from the kernel's layout function of the card and the arm, and the launch reads its bytes off the same function.

## Bad

`constexpr int kSmemBytes = 227 * 1024;` in a kernel, or the host computing the grid from its own copy of the rule.

## Where a decision lives

A decision lives where its inputs exist. One that depends only on the descriptor -- the device's facts and the call's
-- is made before the launch, as a template parameter the matcher picks (a small closed set that shapes the kernel's
structure) or a launch argument the matcher computes, the home chosen decision by decision. One that depends on the
call's run-time data is made in the kernel: matching on the run-time context inside the kernel is as lawful as the
matchers. Where device data shapes shared memory -- the carve is device data -- a block-uniform run-time switch may enter
the code segment compiled for that case, and the segment lays out its own named tiles, sized at compile time for the
case: one lawful way to address faster, not a requirement. What only run time can decide may be laid out at run time
inside a tile, even one tile of all the shared memory, declared beside the kernel ([memory-layout](memory-layout.md#allocation-not-use)); a call that does not fit is
refused at the seam, never clamped in the kernel. The host dispatches nothing on device data.

Blake (2026-11-23): "it is also acceptable to match on runtime context inside the actual kernel of course, the
matchers are just another mechanism of doing tha tbefore the kernel even launches"; "there are reasons to template vs
switch in kernel right? ... ok yeah, that makes sense to me"; (2026-11-24) "So it's not really about facts vs
decisions. Its about dependency availability"; (2026-11-30) "for host data, it can go in the template itself. for
device data, it needs a runtime switch. and the carve is device data".

Blake (2026-12-08): "the compile time memory thing is just about compile time allocation, that doesnt mean you cant runtime address in that allocaitron ... each allocation may be reused temporally for different purposes, and across launches maybe even the same allocation may be addressed differenrly at runtime. its juts about compile time guaranteed worst case needed allocations"; "it applies our scaling rules up front to fit the resoures rather than at runtime, alongside the matcher"; "it may be the case that for carry, the allocation is just one tile with the whole smem, and its all decided at runtime, and that would be fine, but that should still be explicitely declared. ultimately, if you need to figure soemthign out at runtime, then thats what is needed and there is no way around it. you can make addressing faster via uniform switching in the kernel into different compiled segments, but ultimately thats just runtime behavior. you should try get as much as you can in the compile time layout, but not force it so much it makes things worse".
