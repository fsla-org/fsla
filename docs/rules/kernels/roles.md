---
id: kernels/roles
rule: Work goes on warps of its own only for a named reason -- a hardware constraint, an independent chain of irregular work, or code the compiler cannot keep clean in one warp; everything else is interleaved in a chain that reaches its data.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: whether a role's stated reason holds is read from the role's graph and its listing
guide: docs/guides/ilp.md
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

The default is instruction-level parallelism inside the warps a kernel already has. A ROLE is work on warps of its own. It
needs one of three reasons, and the kernel's implementation spec names which one for each role.

1. A HARDWARE CONSTRAINT. The other warps cannot do the work or cannot hold it: an instruction one thread must issue,
   memory only certain warps reach, registers a thread does not have.
2. AN INDEPENDENT CHAIN OF IRREGULAR WORK. Two chains are INDEPENDENT where neither's waits follow from the other's
   progress. Two independent chains in one warp block each other, and no static order of their instructions removes that.
3. CODE THE COMPILER CANNOT KEEP CLEAN IN ONE WARP. Merging would push a hot loop past its registers or out of its
   straight-line form. The reason is stated with what was seen: a spill, a listing.

Work is REGULAR where both its shape and its timing are known before its loop starts. Its count, order and addresses are
fixed, and each result arrives after a latency the hardware fixes: register arithmetic, a shared-memory load. Such work is
interleaved statically, each result issued a fixed distance ahead of its use.

Work is IRREGULAR where either is decided during the pass: its shape (a count that is a list's length, an address that is
a loaded index), or its timing (a result whose arrival time varies: a load or a copy from global memory, a reduction the L2
serves, an arrival another role or an engine sets). No fixed distance hides a wait of unknown length: the warp waits, and
everything behind it in that warp waits with it.

Regular work is by itself no reason for a role. It rides in a chain that reaches its data: a fixed share of it between that
chain's steps, and what is left in a counted loop while the chain has nothing ready. Where a piece of work's pace is set
outside the warp (a store another CTA takes, a global reduction), it is issued no faster than that pace, so the warp never
waits on it with other work ready. Regular work gets warps of its own only under reason 1 or 3.

A role that is light for its reason is accepted. More warps on one chain are the last resort
([a warp that stalls is fixed in the warp](../../guides/ilp.md#one-warp-first)).

## Good

One role turns mask words into token lists, the next word's loads and the list's stores interleaved in its chain. A lane
refills a stage the moment it is released, on a warp of its own because the release follows no other role's waits. A hot
loop at its register limit keeps its own warps, and the block-end loads and paced reductions sit on others, the reason
named in the spec.

## Bad

A fixed walk of loads and stores given warps of its own with no reason named. Two independent chains on one warp, each
waiting behind the other's loads. A run of global reductions issued back to back, so the warp and its neighbours wait on
the memory queue.

## Why

Blake (2026-12-18): "thats our rule, irregular work generualyl needs a new warp, that then executes regular work on it.
if that maeks sense. because we cant detemrinsically ILP irregualr work".

Blake (2026-12-18): "genrally our goal is like independent dependency chains of irregular work sit in their own warp, and
oyu ILP all the regular work in that chain".

Blake (2026-12-18), on a role that held only regular work: "since its regular work, it can merge under our rule. it was
actually wrong to split it. the rason to split is to split out irregaular wokr that cant be propelry spaced. if its
regular, it can be".

Blake (2026-12-19): "the goal of that was to try to find WHY hyou would do new warps vs ILP. the things i could think of
were hardware constraints, code simplicity / compiler quality, irregaular work, since triyng to pipeline irregular work is
not work really feasible and will result in unrelated work getting blocked".

Blake (2026-12-19): "regular vs irregualr is also about like known load times vs dynamic. some things have fixed timings by
the hardware, others dont".
