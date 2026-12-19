---
id: kernels/roles
rule: A role is one independent chain of irregular work on warps of its own; the regular work of that chain is interleaved inside it.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: whether work is irregular, and whether two chains are independent, is read from the role's graph
guide: docs/guides/ilp.md
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

IRREGULAR work is work whose next step depends on data: a list whose length the tokens decide, a packet that may not
have arrived. REGULAR work has its count and its order fixed before its loop starts. Irregular work cannot be
interleaved deterministically, so each independent chain of it sits on warps of its own, and the regular work that
chain feeds or is fed by is interleaved in those warps. Regular work is never a role of its own: it rides in a chain
that reaches its data, and runs in a counted loop while that chain has nothing ready.

## Good

One role turns mask words into token lists, the next word's loads and the list's stores interleaved in its chain; another
expands the packets those lists become, each packet's fetches issued a packet ahead.

## Bad

A fixed walk of loads and stores given warps of its own beside a chain that could carry it; two chains that share no
data on one warp, each waiting behind the other's loads.

## Why

Blake (2026-12-18): "thats our rule, irregular work generualyl needs a new warp, that then executes regular work on it.
if that maeks sense. because we cant detemrinsically ILP irregualr work".

Blake (2026-12-18): "genrally our goal is like independent dependency chains of irregular work sit in their own warp, and
oyu ILP all the regular work in that chain".

Blake (2026-12-18), on a role that held only regular work: "since its regular work, it can merge under our rule. it was
actually wrong to split it. the rason to split is to split out irregaular wokr that cant be propelry spaced. if its
regular, it can be".
