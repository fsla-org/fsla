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

## Good

The skeleton compiles with every real signature, tenant and edge; one component lands, at its floor in its region of the instruction stream, then the next.

## Bad

Two components land at once and an overlap between them is tuned before either is at its floor.
