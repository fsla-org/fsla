---
id: kernels/roles
rule: Justify each dedicated role and worker count. Compare instruction-level interleaving with independent workers under the same resource and throughput constraints.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: whether a role's stated reason holds is read from the role's graph and its listing
guide: docs/guides/ilp.md
---

A role assigns work to dedicated warps. State what each role owns and what requires that
assignment. Count workers within each role separately. A role can serve more than one phase.

Legitimate reasons include a hardware restriction, independently progressing work and
a compiler or storage limit demonstrated by the listing. Name the dependency each split
addresses. A split can be useful for regular work when independent items can keep issuing
while a peer is blocked.

Compare interleaving independent instructions within a warp, assigning separate items to
independent workers, and combining the two where feasible. Use the same work and card budget.
Include register lifetimes, storage, occupancy, control and duplicate work, synchronization,
queue contention and the resources that still serialize progress. Check the integrated listing
and timing. Occupancy alone cannot establish a throughput benefit.

## Good

Separate workers own distinct accumulator intervals. While one worker waits for an operand
another can issue. The comparison charges both for decoding, register use and shared slots.
See the [issue analysis](../../guides/ilp.md#one-warp-first).

## Bad

More warps queue behind the same dependency and the only evidence for the split is a higher
resident warp count.

## Why

Earlier designs favored within-warp interleaving. The comparison above also covers regular
work with independent owners. The need to justify a separate role remains.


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
