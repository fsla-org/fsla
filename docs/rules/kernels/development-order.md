---
id: kernels/development-order
rule: A kernel is composed from stub components first, then each component is implemented into the skeleton and brought to its floor before any cross-phase lever.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: the order is read from the change's history
guide: docs/guides/components.md
---
FAMILIES: every family's implementation; a family's own version of this rule is `docs/rules/kernels/<family>/`, and none exists.

A stub has the real signature, shared-memory tenants and edges and does the cheapest correct-shaped thing. A component is implemented in its DAG form from its first line, its graph and its registers worked out before code and kept in its implementation guide or its code ([process](process.md#the-dag-first)); its spec states roles, edges and contracts, not the schedule. A component's floor is its region's in the kernel's instruction stream: what its instructions executed, at the card's best rates, its counts read against the work the component must do. A design verdict is never drawn from a build whose components are not at their floors.

## One large piece at a time

A component is one large independent chunk of the kernel, never a small slice of one. Its time is predicted before it is built. It is
timed on its own, in the real kernel with what follows it a stub, then with the ones before it, and the next one starts only when it is
near its floor. A change to it is tested by a small timing. A profile or another large inspection is taken only where a time is poor or
misses its prediction. The CPU replay and the complete program come first ([process](process.md#the-complete-program-first)).

Blake (2026-12-21): "i think the cpu replay and writing actual sass stuff is important, but a good way ive found is you break the
kernel down into atomic roles / pieces and you build each one at at time, measyre on their own, then add th enext, measure, etc. and
dont move onto next until the piece is near its floor. adn by roles i mean like ont atomic thing, not small slices, a large
independent chunk. and then you iterate by small timings and to test chagnes, and only do profiesl / large inspectiosn if you arent
getting good results or your presdiions being matched"; on adding it here: "ok".

## Good

The skeleton compiles with every real signature, tenant and edge; one component lands, at its floor in its region of the instruction stream, then the next.

## Bad

Two components land at once and an overlap between them is tuned before either is at its floor.
