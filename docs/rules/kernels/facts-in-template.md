---
id: kernels/facts-in-template
rule: A card's facts reach a kernel as constants of its build and the kernel derives every quantity the card decides; shared memory is the layout's named tiles from the card's whole budget, and what only run time can decide is a declared run-time tile.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: //:ratchet_facts_in_template, //:named_tiles, //csrc/fsla:ast_grep, //:ratchet_gate_gaps (literal_in_comparison: a number inline in a comparison or a static_assert; table_by_card: a fact chosen by the compute capability; tile_carved_at_run_time: run-time offset arithmetic on a tile that is not declared a run-time tile); review: the host computing the grid from its own copy of a rule
---

Compute a decision where its inputs are available. Keep device data on the device. Use a
literal only for a hardware fact, a declared closed-world bound or an encoding.

## Good

A tenant's rows come from the kernel's layout function of the card and the arm, and the launch reads its bytes off the same function.

## Bad

`constexpr int kSmemBytes = 227 * 1024;` in a kernel, or the host computing the grid from its own copy of the rule.

## Where a decision lives

Before launch the matcher chooses the arm and the launch code derives the grid and storage
envelope. Use the same sizing calculation at every boundary. Refuse a call that cannot fit.

An arm may compute a layout or read a published device plan. The arm's capacity must cover
every legal layout, including simultaneous uses of aliased storage. Runtime offsets belong
inside a [declared tile](memory-layout.md#allocation-not-use). A [checked dispatch](uniform-switch.md)
is needed when selecting a compiled implementation. Ordinary bounded addressing can use
the plan directly.

Blake (2026-11-23): "it is also acceptable to match on runtime context inside the actual kernel of course, the
matchers are just another mechanism of doing tha tbefore the kernel even launches"; "there are reasons to template vs
switch in kernel right? ... ok yeah, that makes sense to me"; (2026-11-24) "So it's not really about facts vs
decisions. Its about dependency availability"; (2026-11-30) "for host data, it can go in the template itself. for
device data, it needs a runtime switch. and the carve is device data".

Blake (2026-12-08): "the compile time memory thing is just about compile time allocation, that doesnt mean you cant runtime address in that allocaitron ... each allocation may be reused temporally for different purposes, and across launches maybe even the same allocation may be addressed differenrly at runtime. its juts about compile time guaranteed worst case needed allocations"; "it applies our scaling rules up front to fit the resoures rather than at runtime, alongside the matcher"; "it may be the case that for carry, the allocation is just one tile with the whole smem, and its all decided at runtime, and that would be fine, but that should still be explicitely declared. ultimately, if you need to figure soemthign out at runtime, then thats what is needed and there is no way around it. you can make addressing faster via uniform switching in the kernel into different compiled segments, but ultimately thats just runtime behavior. you should try get as much as you can in the compile time layout, but not force it so much it makes things worse".
