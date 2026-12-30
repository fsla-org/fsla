---
id: interface/descriptors
spec: Each call builds its descriptor from validated facts. Matchers select compiled arms. Runtime planning stays internal to the implementation.
applies-to:
  - "fsla/ops/descriptor.py"
  - "fsla/ops/produce.py"
  - "csrc/fsla/src/common/plan/**"
  - "hardware/**"
---
## What

A DESCRIPTOR is the validated run-time context of a call: every device fact (from the card's hardware facts) and every
call fact (the bundles' extents and declaration, whether a state is supplied, the operands' device), checked
against the contract before any launch, reusable and hashable. It is built by each call from what it is handed, through
the prefill, decode and producer builders. Each caches the 128 most recently used call shapes.
The keys and results hold scalar facts and device indices. Eviction frees the cache's reference.
A prepared launch retains its own descriptor. Fixed kernel schemas and device windows are cached separately.

<a id="widths"></a>A kernel's level width fact (`width_bits_k`) is the log2 of an ALIGNED width, a power of two from 16 to 256: the
kernel ops' descriptors take no other. Any logical width from 1 to 256 is the producer's, which writes the aligned
topology ([two topologies](../state/format.md#two-topologies)).

MATCHERS distil the descriptor to an ARM, one compiled instance of a kernel; the set of arms is generated from the
families' declarations, never kept as a list, and adding an arm is adding descriptors. A user never registers an arm at
run time ([shipping](../build/shipping.md)).

THE ARMS COME FROM THE DESCRIPTORS THROUGH THE MATCHER, one way for every family that has one: a kernel registry
(`hardware/kernels/<kernel>/`, its `schema.json`) holds its ACTIVE descriptors (`descriptors/`), the contract its kernels
serve, and its OWED ones (`descriptors/owed/`), the contract not served yet, each naming the kernels it waits on. An owed
descriptor WITHHOLDS ONLY THE KERNELS IT NAMES: the matcher of a family whose kernel it names skips it (that kernel has no arm
there), the matchers of every other family of the op read it as they read an active one, and a call that launches a kernel it
names -- the op's own call, which launches every kernel of the op -- is refused by name before any launch, naming the kernels it
waits on, until it is folded into the active set. A descriptor made for one kernel of the op (a per-kernel test, the kernel's
own launch) is refused only if the descriptor waits on that kernel. The build's arm generator (`arms_gen`) evaluates each
family's matcher -- its launch function's arm half, exact over a descriptor's ranges -- over the contexts its kernel reads:
decode's over decode's, the planning launch's, the carry's, the intra's and the readout's (`common/plan/prefill_arms.h`)
over the prefill's, each reading the part of the descriptor its arm is keyed by, a family's contexts being the active
descriptors' and those of the owed descriptors that do not wait on its kernel (`//hardware:contexts.<family>_<kernel>`). A
descriptor no arm covers fails the build, naming a
point of it; the arms the descriptors reach are the family's arms, so a listed arm no descriptor reaches cannot be built
(the build compiles a unit for each arm the matcher's output names, when it runs:
[the build graph](../../guides/build-graph.md#arms)). Each of the prefill's hosts dispatches the arm its matcher picks from
the call's descriptor. An op's kernels share its descriptors. The public prefill descriptors cover four depths and three
value-width ranges at each depth. Each matcher takes the facts its own launch needs.

The producer entries have independent registries and matchers. Both take logical `width_k` from 1 to 256,
or zero for absent levels, and use the same alignment rule.

* `produce_prefill` takes the token count. Its matcher (`common/plan/produce_prefill_arms.h`) selects
  `residues`. Training forward requests `residues=1` through `lo=True` to save low-order planes and gains.
  The launch checks the supplied planes and gains against the descriptor before writing any output.
* `produce_decode` requires [one token per sequence](../kernels/producer.md#decode-mode) at the call boundary.
  Its matcher (`common/plan/produce_decode_arms.h`) selects `stamp`. Public calls are unstamped.
  Internal measurements can request [stamps](../measurement/stamps.md).

Keep the public call independent of hardware choices. The matcher selects the compiled arm,
and the launch code derives the grid and workspace envelope from validated facts. Masks and
density are operands. A kernel may use them to choose a layout within that envelope.

<a id="plan-never-changes-result"></a>A runtime plan must preserve the mathematical result.
Check different legal plans for the same operands against the oracle under the same numerical
contract. Only the mask permits omitting contributions.

The call owns the launch operands and workspace. For example, the prefill planner publishes
a record per writer and the carry consumes those records. A prepared measurement can reuse
a plan while its planning inputs, workspace and launch assumptions remain valid.
A descriptor cache hit alone cannot establish that a plan is reusable.

SELECTION IS GENERIC AND SWAPPABLE: descriptor, then matcher, then arm; the dispatch consumes the arm alone, so a
matcher's logic -- a cost model among them -- is replaced without its callers changing.

### First derivatives

The [training node](../kernels/prefill-backward.md) uses two independent families. The
`prefill_backward` registry serves the backward planner, both carry scans, intra and readout. It receives the aligned
widths, state order, physical and logical length, value width, term count, writer geometry
and presence of a private boundary. The `produce_prefill_backward` registry takes the logical
producer geometry, both lengths and requested gradient bits in floating input order.
Both registries start with owed contexts. A composed call uses the whole family. An isolated
measurement requests its own entry with `serving`. Move a context to active coverage only when
all its entries are built. The forward matchers read neither registry.

## Why

Blake (2026-08-05): selection stays generic and swappable, so his own re-derivation of the heuristics later is a swap;
(2026-11-22) "data chagnes the mathematics, plan changes the execution of those mathematics. thats the exact spec
we want"; (2026-12-01) "There is no plan anymore, that's why there is the descriptor system" and "Arm registration is just
be adding new descriptors. That's the paved path".
