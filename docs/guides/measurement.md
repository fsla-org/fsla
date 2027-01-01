# Measurement — the method, the instruments and the record

Every performance number this repository publishes is taken by one method, with one stopwatch per comparison, and
stored with its provenance at the label of the target that produced it. This document is what that sentence means.

| layer | where | answers |
|---|---|---|
| cells | fsla-devtools' central registry `fsla_devtools.cells` (fsla's reading: `measure/cells/`) | WHAT is measured: an input in one form, named once for every package by its own fields, with its draw, seed and proven regime |
| subjects | `measure/subjects.py`, `measure/provider.py` (fsla's runner) | WHICH launch is timed on a cell, at which LEVEL, its untimed reset, and which cells this binary cannot run |
| timing targets | `measure/BUILD.bazel`, `measure/entries.bzl` (fsla-devtools' `bazel/defs.bzl`: `timing_bundle`, `timing_entry`, `device_session`, `diff_side`) | WHAT IS TIMED: each entry an arm on a cell in this tree's bundle, each session or memory pass a device action over entries (`bazel build`); each diff side a surface on its cells |
| instruments and stores | `measure/BUILD.bazel` (fsla-devtools' `bazel/defs.bzl`: `instrument`, `results_store`) | WHAT IS RECORDED of a build: a build output (the static manifests) or an instrument's JSON (the oracle tier on the device), each a store target that `bazel build` stores through the store step unless the store holds it |
| bundles | fsla-devtools' `bundle` tag and `exported_entry`, fsla-bench's `measure/` | WHAT fsla-bench RUNS: this package's entries and sides of two commits, each built in its own workspace by its own pins, in the bench's sessions and diffs |
| method | fsla-devtools' `fsla_devtools.timing.session` | one fresh process for each configuration on each pass |
| preconditions | the session program, `measure/provider.py` | what the box and the binary must be first |
| statistics | the session's worker summaries | how to compare times under the recorded protocol |
| record | `fsla_devtools.results` (the measurements store) over the data repository, fsla-results | where a number lives afterwards, and which stored samples are a baseline |

fsla times itself with `bazel build --gpu_work //measure:session.kernel-produce-prefill-h512-t2048` and records its instruments with their store targets
(`bazel build --gpu_work //measure:store_oracle_tier`, `bazel build //measure:store_static_manifest`); fsla-bench consumes this
package's entries of two commits as BUNDLES -- each commit built in its own workspace by its own pins -- and times them
beside its attention reference. Both use `fsla_devtools.timing.session`. The number of processes per member
depends on the target.

## <a id="entries"></a>Timing entries and their bundles

A TIMING ENTRY is a Bazel target (`timing_entry`, this tree's wrapper in `bazel/defs.bzl`): an executor of
`measure/provider.py` (`timed`, one of fsla's arms by name) on central cells named as
targets (`@fsla_cells//:<cell>`, each the cell's description -- its record and the digest of the code that draws it,
never its tensors). `measure/entries.bzl` declares one entry an arm and a cell, `<arm>_<cell>`: every subject of
`measure/subjects.py` on every central cell of its kind, a layer's decoded token on the layer cells that take steps (the
decode step's own on the decode cells), selected by the
cells' own fields (`@fsla_cells//:cells.bzl`), never by a name's spelling; an arm this line does not build records its
refusal when a session sets it up. The entries share ONE BUNDLE (`//measure:bundle`, `timing_bundle`): everything a
worker imports and reads, as runfiles -- the `fsla` and `measure` packages, the contract registry, the library with its
build record, and the arm tables laid out at `build/generated/`, where `measure/provider.py` reads a tree's -- and its
manifest: the commit, branch, checkout name and uncommitted diff the build was stamped with
([`build-graph.md#stamp`](build-graph.md#stamp)), the digest of every file the bundle holds, and the environment it runs
on. `fsla` and the extension must load from inside the bundle (its `binds`), which the session checks of every member.

## <a id="sessions"></a>The method

Run `bazel build --gpu_work //measure:session.kernel-produce-prefill-h512-t2048` to build the bundle,
measure the producer on its cell and store the sample. The `device_session` target runs the timing program
in one device action on an exclusive card. The device action holds the card until the session ends.

**One process per configuration and pass.** Under `independent/v1`, a member is one entry on one cell.
The run seed shuffles the member order once. Alternate passes reverse that order to balance drift.
The `processes_per_member` setting gives the number of passes. Development uses one and fsla-bench
uses two. Each member starts a fresh process on each pass. That process finishes setup, warmup,
timing and checks, then exits before the next starts. Even entries sharing a bundle run separately.
Each process uses the bundle's interpreter and import path. A different cell draw implementation
or a bound module loaded outside the bundle fails the member.

**Warmup and sampling.** The stopwatch runs ten eager warmup calls before graph capture. Each worker
then discards at least ten replay calls (`warmup`). Between calls the entry restores any state the
previous call changed. Reset and host dispatch stay outside the measured interval.
The default adaptive run starts with eight rounds of eleven attempts each. Every worker tracks its own
accepted samples, throttled calls and noise history. After the minimum rounds, a worker stops at a round
boundary when it meets the sampling and noise criteria or reaches its own 15-second timing budget.
Setup and warmup are outside this budget. The action timeout covers the entire session.
A stable noise estimate can still describe wide variation. Read the spread and exit reason together.

**Reading a session.** The output and semantics both name `independent/v1`. Each sample identifies its
member, process, round and rep. Round numbers are local to a worker. There is no interleaved position.
Read each member's `workers` for execution order, realized build and plan, call counts, timing breakdown
and outcome. Check that every required worker succeeded and measured the same configuration before
using the member's time. A failed member can leave successful peers in the record.

Each worker contributes the median GPU time of its accepted calls. The member's `pooled.gpu_ms` is
the median of those medians, so a worker that took more calls has the same weight as the others.
A single worker gives no estimate of variation across processes. For two workers report both medians
and their spread. Use the [comparison rule](../rules/measurement/comparisons.md) for working decisions.

**Storage and memory.** The session is one sample at its target label. Its semantics include the entries,
cells, bundle digests, environments, timer, sampling settings, clock policy and device facts.
Its provenance identifies the builds and host. The separate memory pass
(`device_session(memory = True)`, `bazel build --gpu_work //measure:memory`) measures each entry
and cell alone and stores its result at `@fsla//measure:memory`.

## <a id="preconditions"></a>Preconditions, which the session's worker and program hold

Not a checklist: the session's worker (its declared needs, fsla-devtools' README.md#the-one-worker) and the session
program do each of these, and no flag skips one.

| step | what happens |
|---|---|
| card | THE CARD IS A NEED: a session declares the one card the floors price (`TIME_NEEDS`'s `card_b200`, fsla-devtools' README.md#gpu-routing), so it runs on that model and never on another card of the built architecture. |
| GPU lock | the card's GPU lock exclusive (`gpu_exclusive`), taken by the session's worker for the whole action, before the program starts; the program takes no lock of its own. |
| quiet lock | the machine's quiet lock, shared as every action holds it, or exclusive where the session needs a quiet host (`host_quiet`): then no other action of ours runs beside it on its machine. |
| clock | THE CLOCK IT RAN AT IS RECORDED: real-world performance is measured at the card's own clocks (Blake, 2026-11-27), so no session target here locks one; the session program reads the SM clock itself around every timed call (fsla-devtools' docs/specs/measurement/timing.md), so a session names no clock reader here. |
| binary identity | building an arm refuses a binary whose build record marks it an iteration build or that lacks an arm its tree declares, and asks the device for the subject's family stamp, refusing the arm without it: a path or a hash passes against a stale extension, a device-side fact does not. |
| extension identity | each worker reports the file every module the entry `binds` (`fsla` and the extension) was loaded from, and a file outside the entry's bundle refuses the member: an import path that names another tree (a checkout's venv, another output base) otherwise answers with that tree's kernel while the record carries this tree's commit. |
| tree identity | every bundle carries its workspace's stamp -- the commit and the sha256 of its uncommitted tracked diff -- and every stored session names each bundle's; a stored number names a commit, so the store refuses a sample whose checkouts carry uncommitted changes (a measured variant is a commit; a row's unstored sample is its build output), a workspace that stamps no commit is refused, and a status command that fails fails the build. |

## The host a measurement runs on

The router reserves an exclusive B200 for the session.

* **Size each configuration separately.** A single worker must have room for its fixture, graph,
  workspace and reset snapshots. Each process releases its allocations before the next configuration
  starts. Estimate each peak before launch and allow headroom. The test tiers cap their process's share
  of the card (`tests/conftest.py`). Timing workers have no such cap.
  Inspect each member's memory pass (`bazel build --gpu_work //measure:memory` or fsla-bench's
  `memory.<group>`) alongside its timing. The `inventory` counts backing bytes once across state,
  inputs, parameters, outputs, workspace and reset snapshots. The execution estimate and the allocator's
  observed peak have different scopes. Inspect eager samples after reset, capture residency, replay
  samples and teardown separately. To fill a grid, increase the number of heads or the batch at a shorter
  sequence length.
* **A foreign consumer of the card inflates every number.** Another context time-slices the card and stretches wall time
  and `clock64` cycles alike (the counter runs while ours is preempted); the clock lock proves the SM clock, not that
  our context owns the device. Before reading an absolute number, and whenever a whole run shifts uniformly, read the
  idle utilization (`nvidia-smi --query-gpu=utilization.gpu,utilization.memory --format=csv` with nothing launched); not
  ~0%, stop measuring and tell the owner. The 0x4 clock-event flag under sustained dense load (the card's boost power
  limit) is not this: rule out the repository's own processes first.

## Timing boundaries and comparisons

Use `kernel` for one isolated launch. Time carry planning and carry separately. The three forward scopes
below share the same layer workload.
Check `Subject.level` before comparing members.

The subject prefix gives both `scope` and `level`. Export the scope alongside the arm
so a cross-build session can check its boundary before admitting an entry. Compare the same
scope, causal workload and retention. The op receives ready operands. A projected call starts from hidden inputs
and stops before the output map. A layer call includes head assembly and one output projection per token.
Token-first execution projects each completed range. Head-first execution projects the assembled prompt.
Time every head block, token range, intermediate transfer and output assembly in the same call.

| Workload | Public op | Projected | Layer |
| --- | --- | --- | --- |
| Stateless | `op_prefill_stateless` | `projected_prefill_stateless` | `layer_prefill_stateless` |
| Retain from zero | `op_prefill_retaining` | `projected_prefill_retaining` | `layer_prefill_retaining` |
| Continue | `op_prefill_continued` | `projected_prefill_continued` | `layer_prefill_continued` |
| Decode after prefill | `op_decode_populated` | `projected_decode_populated` | `layer_decode_populated` |
| Decode from zero | `op_decode_empty` | `projected_decode_empty` | `layer_decode_empty` |

For populated FSLA calls each worker runs production prefill once outside timing. Each replay starts with
the same state, restored in place outside timing. The layer's retaining calls use its own allocated continuation.
A one-token call with live state uses decode. A populated result requires numerical carry.
The isolated `kernel_carry` times one numerical launch over an already prepared plan.
See the [carry guide](blackwell/carry.md#measurement-boundaries) for its current scope.

A synthetic decode cell supplies the ready operands for `op_decode_synthetic` and the prepared launch for `kernel_decode`.
On carry cells `op_prefill_synthetic_stateless` and `op_prefill_synthetic_retaining` take a drawn bundle. These controls have no production prefix.

`//measure:session.op-prefill` times both controls on the same 65,536-token draw and a separate
1,024-token continuation after a 4,096-token production prefix. All three take ready operands
and include planning, carry, intra and readout. Layer-cell op fixtures request whole 64-token
tiles from the producer and return only the logical output rows. Prefix creation and state reset
are outside the measured call.
Kernel subjects report their stages. The provider records the original cell, timed and prefix plans,
support statistics and physical fixture storage by category. Support counts logical digits of the stored rows.
Each read term has its own product.

The layer fixture (`measure/cells/layer.py`'s `Fixture`) creates its inputs on demand.
The timing provider observes the layer's actual prefill selection during setup. It records the strategy, its
limits, the resolved token ranges and head blocks, and the modeled `working_memory_bytes` at the measured
boundary. The `working_memory_model` tag `call-peak/v1` includes newly allocated output storage.
Keep historical unversioned estimates separate. They exclude the public output. Compare the current
estimate to warmed eager peak allocation minus the live starting allocation. Allocator rounding and
library workspaces can affect that difference. For a populated prefix its independent selection is in
`prefix_plan`. Decode and public op calls
make no prefill selection for the timed tokens. Their strategy and layer working-memory estimates are null.
During warmup and capture the same selection must recur for the recorded input. Each call selects once and
graph replays reuse the captured calls. The separate eager allocator peak includes live fixtures. Count only the
retained plane as recurrent state, excluding any reset snapshot.

Every numerical entry identifies its required independent FP64 test. The target is a coverage requirement only.
Before publishing latency, link a passing validation record for the same scope and dispatch. A representative
case must explain any changed dimensions and address size-dependent risks separately. Keep unverified timings
as diagnostics. A ratio also requires passing evidence for the other member.

## The reference

For a published comparison against FlashAttention, measure both implementations at the same point
in one independent timing session. Match causal scope, dtype, width, prefix length, populated storage
and timed updates. Record the state source for each method. FSLA runs production prefill and FA4
uses a drawn KV cache. Record the actual backend and dispatch path. Native FA4 uses the CuTe interface.
Torch-dispatched controls check the configured FlashAttention implementation before timing.

<a id="incremental"></a>
THE INCREMENTAL CELL is the headline (Blake, 2026-10-18): the time to process `c` NEW tokens given `T` tokens already
absorbed, for a model of state count `N`. FlashAttention's `c` queries attend over a KV cache of `T + c` keys,
bottom-right causal (the entry's `context` parameter); FSLA's layer runs the `c` tokens' producer, carry
from its `N`-leaf state and intra. FlashAttention's cache grows with `T`. FSLA's state size stays fixed once its
state holds the history, so the comparison is a grid -- `T` in {0, 4K, 16K, 64K, 256K, 1M} by `c` in {1, 512, 4K, 16K},
the model's hidden width and heads stated -- never one number. Each side's per-call overhead is in its time:
FlashAttention's KV read and launch; FSLA's state load and store (its HBM round trip, projected from the state's bytes),
launch, partial last window and wave quantization.

AT LAYER LEVEL, WITH BOTH SIDES' PROJECTIONS: FlashAttention's QKV projection of the `c` tokens (the entry's `hidden`:
one cuBLAS GEMM for every head, the library's own form) against FSLA's producer (its routing, gain and values: its
wider per-head outputs against QKV's 192), so a number is what a user pays. The joint read gives FSLA's output
projection H_w × d_v input channels. Projected measurements stop before this map. For full comparisons include
both methods’ actual output projections and report both input widths.

`N = L` -- `T = 0`, `c = L`, the whole sequence from zero tokens -- is the grid's whole-sequence case and the
capacity-fair point a single-length cell states (`N = L`); it averages FlashAttention over contexts from 0 to `L` and
holds one FSLA call's overheads, so it is never quoted alone. A missing production path leaves its row unavailable.
Never infer a complete call’s latency by summing component times.

<a id="quoting"></a>
## Quoting a comparison

- THE BASELINE is attention over its KV cache (and wide monolith layers), whose state grows with the context -- not
  single-state linear attention: the method's case is a bounded state against a growing cache, and at `N`
  proportional to `L` the state stays under the cache while its key width is small, so that regime's problem is
  compute, which the activation's sparsity decouples (the user's framing, 2026-07-01).
- CAPACITY-FAIR POINTS (Blake, 2026-08-01): a gap is never quoted from a cell where FSLA holds `N` states while
  FlashAttention attends over `L < N` tokens -- attention is quadratic in `L` and FSLA flat in it at fixed `N`, so the
  cell charges FSLA capacity rent at short-context prices. Headline figures put measured points at capacity-fair
  `(N, L)`, FlashAttention run at `L = N`, and share one x-axis, addressing capacity; an `L < N` cell extrapolates
  per-token latency only.
- EVERY RATIO CARRIES ITS LABELS (Blake, 2026-10-24): the card, the level (op or layer), the depth and the sparsity.
  The headline is end-to-end layer time with the op-level number beside it, at a head at scale, depths 1-4 shown; a
  GeForce op-level ratio is never the headline.
- THE OPERATING POINT `N ~ sqrt(L)` is quoted beside `N = L`, never instead (Blake, 2026-10-31: "sqrt(L) is context,
  not the bar"); `N = L` stays a target the kernel must do well at.
- AT SCALE (Blake, 2026-07-30: "we should be testing the large regime too"): every performance-bearing change is timed
  on at least one at-scale cell (`N >= 65536`, the largest `L` that fits) at both ends of density
  (`docs/rules/measurement/comparisons.md`). The small cell is the SMOKE cell, never "flagship"; a conclusion drawn on toy cells
  alone is labelled cell-bound. A small state is a depth-1 cell (Blake, 2026-09-14: "If you want small, just use depth
  1"), never a sub-floor depth-2 rung.
- Retain the original commit for each measurement. Report losses, parity and unresolved comparisons.

## The stopwatch

The session records the devtools stopwatch, `cuda_graph_stamps+l2_flush+blocking`.
Each timed call is one replay of a captured CUDA graph. The worker clears the stamp slots, flushes
L2 and blocks the stream while queuing the replay. Two timestamps inside the graph bracket the launch.
They give its GPU time and SM clock. The `trace` option adds per-kernel windows from separate traced
replays (`fsla_devtools.timing.stopwatch`).

Use plain replay time for latency. Warpline stamps attribute cycles, spans and waits within the kernel.
Read a stamped or profiled run beside its plain twin. Profiling under `ncu` introduces replay and
cache effects that change duration.

<a id="comparing-two-builds"></a>
## Comparing two builds

Judge each configuration by its own independent samples. The two records can come
from separate sessions. fsla-bench's `baseline` bundle is the commit a run names
(`--repo_env=FSLA_BASELINE=<checkout or sha>`, else the head of fsla's master), built by its own pins, its `candidate`
the checkout the run names. A single command can collect both
[bundles](#bundles) for a group.

```bash
bazel build --gpu_work //measure:session.<group> --repo_env=FSLA_CANDIDATE=<this checkout>    # in fsla-bench
```

Run both builds at the card's own clocks. The session records the clock policy in its semantics
and the observed clocks with the samples. Reserve locked clocks for isolation work such as
`:inspect.<mhz>`. For a question about cycles, inspect `sm__cycles_elapsed.max` for each launch
under `ncu`.

## Comparing independent timings

For `independent/v1`, divide the candidate's
`pooled.gpu_ms` by the reference's for a latency ratio. For speedup, divide the reference time by
the candidate time. Check both members' workload, scope, validation, builds, device, timer and
worker coverage. Record both source runs and check the identity and dependencies of each
measured entry. Reuse a reference across sessions only while those checks hold. Preserve
the raw timings, numerical evidence and reasons for excluding a comparison when correctness
or coverage is unresolved.

Report the worker medians and flag uncertainty if the difference is within process spread or
the direction depends on the worker. A descriptive ratio alone cannot establish a regression.
Workers stop independently, so matching round numbers across members have no statistical meaning.

## SASS

warpline's census of the library's static manifests and its same-code check of two builds' manifests are the instruments
([`census.md`](census.md#the-same-code)). Two binaries in a comparison may be built at different paths
([`docs/guides/building.md#kernel-identity`](building.md#kernel-identity)): a kernel's `code` is of its instructions alone.

**Measuring a kernel's register DEMAND at a bound it does not ship at** is a
scratch-tree edit — copy the tree, change the `__launch_bounds__` CTA argument at
the instantiation, read its census there ([`census.md`](census.md)), read the spill
column — and never a flag on the shipped tool, because a tool that can force a
bound is a tool that can report a number nobody ships.

## What is deliberately not here

* **A second method.** One program times every subject (`fsla_devtools.timing.session`), whether this tree's session or
  fsla-bench's over two commits runs it: two methods are how a harness comes to disagree with itself.
* **A committed SQLite database.** A binary blob has no diff and cannot be reviewed. Any query artifact is
  derived and ignored — see the record below, which is exactly this design.
* **A flat percentage threshold.** Read a measured difference alongside worker variation,
  coverage and timer resolution.

## <a id="bundles"></a>Comparing bundles

A cross-commit session can collect both configurations together. Each still runs independently.
For comparisons across sessions, identify both source records. fsla-bench names
two BUNDLES (fsla-devtools' `bundle` tag): `baseline`, a commit of this repository a run names (`--repo_env=FSLA_BASELINE=<checkout or sha>`, else the head of
fsla's master), and
`candidate`, the checkout a run names (`--repo_env=FSLA_CANDIDATE=PATH`). Each is built in ITS OWN workspace through
its front door (`bazel --bundle NAME [PATH]` in the bench, which a run naming the candidate does first) -- a commit
checked out under the machine's bundle cache and built by its own pins, the machine's fsla-devtools override dropped;
a checkout in place, with it, its lockfile held as it is -- and what `//measure:all` holds of `_timing_entry` targets
(entries, diff sides) is kept by content in the bundle cache with this tree's environment lock
(`requirements.lock`) and its fsla_devtools, and read into a repository of the bench: `@baseline//:kernel_produce_prefill_<cell>`
is this tree's entry of that commit, its bundle the commit's own, on an environment the bench composes from that lock. A record names each member by that label and by its bundle's digest and stamp. A
commit older than the `timing_entry` rule is no bundle, and a commit predating an arm contributes none of it to a
session; the candidate must have every arm the bench's groups name, or the bench's analysis fails.

<a id="the-diffs"></a>THE DIFFS. A SIDE (`diff_side`, `measure/entries.bzl`'s `SURFACES`) is an executor of
`tests/oracle/sides.py` over its cells in the sides' bundle (`//measure:side_bundle`: this tree's bundle and the
oracle's sides): `side_oracle` (the fp64 oracle forward and backward, on the oracle-tier carry cells whose retained
state is under `RETAINED_STATE_BUDGET`), `side_producer` (the routing reference), `side_carry-kernel` (on the device). A
DIFF (`diff_verdict`) is two sides under one named rule -- `bit-identical`, the per-slot clause rule mirroring the
oracle's, or `support-equal` -- with a claim (`expect` same or different); its tool produces each side on its own
bundle's interpreter and compares them, and its gate (`diff_test`) fails a claim not held. A side proves its library
loaded from inside its bundle; two sides of one bundle and one executor are refused; a comparison that compared fewer
quantities than it declared, or a cell only one side could produce, does not hold; a cell both sides refuse is listed
and not counted. Across commits fsla-bench pairs each surface BOTH bundles export under ITS rule for it (`RULES`) --
the oracle bit-identical, the producer support-equal -- as `diff_<surface>`, its gate `diff_<surface>_test` (`bazel
test --gpu_work //measure:diffs`) and its store `store_diff_<surface>`, stored at its label
(`@fsla_bench//measure:store_diff_<surface>`); a reference that exports no side gives no diff. Verdicts are stored,
tensors never. The carry kernel's side has no rule across commits (no commit states its reassociation); against its fp64
inter term it is graded inside this tree (`tests/oracle/tolerances.py`'s `CARRY_NUM`, a derived share of each slot's
operand magnitude).

## <a id="instruments"></a>The instruments

AN INSTRUMENT is a tool's JSON over the files it reads (fsla-devtools' `instrument`, this tree's wrapper in
`bazel/defs.bzl`): the tool runs in a tree of copies of those files, and one that cannot run on what it was handed
writes `{"refused": WHY}`, which is its output and stops nothing else, while one that fails fails. Without a device it
is an action, its JSON a build output; ON THE DEVICE (`needs = [...]`, the build's architecture) it is a device action,
routed by its needs as a device tier is and keyed on the platform it ran on, its JSON a build output too (fsla-devtools'
README.md#instruments): a machine none of whose platforms serves the needs refuses it by name.

A STORE TARGET (fsla-devtools' `results_store`) records a build output: `bazel build` stores each of its files as a
sample at the store target's own label, of the record its semantics key -- the source's label, the file's name, an
instrument's arguments and the content digest of every input it depends on (an instrument's tool, files and
environment; the `inputs` it names) -- with the stamped commit as its provenance, through THE STORE STEP, the one action
that writes into the store: it runs in Bazel's linux-sandbox on this machine's own platform, where the store's `records/` is mounted at a
fixed path, the one host directory it writes (fsla-devtools' README.md#the-store-step), and asks the store first: when the record
already holds this outcome nothing is stored, so a second build stores nothing. A refusal is stored as a failed sample
naming why. A store target is `manual` (a pattern never stores) and compatible only where the dev config names a store;
building its source (`bazel build --gpu_work //measure:oracle_tier`) produces the output and stores nothing, and another store is
another `store.root` in the dev config.

| target | records | keyed by |
|---|---|---|
| `//measure:store_static_manifest` | each built architecture's static manifest (`//:static_manifest`, warpline's, the library's figures, each kernel's units judged by its own `:check`: [`docs/guides/ptxas-signatures.md`](ptxas-signatures.md)) | the library and warpline's checker |
| `//measure:store_oracle_tier` | the oracle tier (`measure/oracle_tier.py`): every arm's result file from the kernels' oracle batches (`:oracle.batch<i>`), read on a CPU -- the arms that failed or ended without an outcome (a stored fact), every per-slot comparison's margins and the worst per slot; the batches are device actions, built where a platform serves their needs | the tool, the library and the tree (the platform it ran on keys its build output) |

The build's SASS signatures (`docs/guides/ptxas-signatures.md`) are no instrument: each kernel's `:check` judges its own on every build.

A question about the machine itself, rather than a shipped kernel, is warpline's: its hardware facts and the rates its probes measure.

## The measurements record: `fsla_devtools.results`

Every measuring tool stores what it measured through one library, fsla-devtools' `fsla_devtools.results`, into the
data repository, fsla-results, which holds data and no code: `store.root` in the dev config (`bazel --machine init` names
the `fsla-results` checkout beside the checkouts), its `records/` the store's backend. A result measured in any
worktree of a machine lands in that one checkout, visible to every other at once, and reaches another machine's by git
(`bazel run //:checks.results -- commit`, then a push and a pull). The store refuses a sample whose stored output or provenance holds a home
directory's path (`/home/<user>`, `/Users/<user>`, `/root`, a Windows user's directory), and a timing sample whose
provenance does not name, for every checkout it ran, that checkout's commit (`checkouts.<owner>.git_sha`).

<a id="the-data"></a>THE DATA THIS TREE READS AND CITES is the data repository at ONE commit, pinned in `MODULE.bazel`
(fsla-devtools' `environment.data` tag, `@fsla_data`, by the commit's archive digest), never the live checkout: a doc
cites a record by a sample's output, `data:records/<workspace>/<package>/<target>/<run>/output.json` (fixed bytes: a
stored sample is never rewritten), which `//:checks.docrefs` resolves inside the pin, and a tool that reads a record reads it there,
a check handed its root by the graph (`FSLA_DATA`, `measure/data.py`); no gate reads a record (a kernel's floor judges its
`:time` session's output against its counters session's, [`floors.md`](floors.md#the-gate-on-the-tree)). A
kernel's stored time is a device action routed by its needs, whose output is the sample
([`floors.md`](floors.md#a-kernels-measurements)): `bazel build --gpu_work //csrc/fsla/src/<kernel>:time.store` measures on a
platform that serves them and the store step stores the sample into the store's checkout (at the `:time` target's label),
never this tree, and it becomes citable when a commit of the data repository holding it is pushed and the pin moves to it.
A sample marked `backfilled` holds a file the data
repository kept as written, its bytes the output unchanged, with the file's path in its mark.

<a id="a-commit"></a>A STORED NUMBER NAMES A COMMIT ([the tree identity](#preconditions)): a tree with uncommitted tracked
changes is never stored, and no diff is ever stored as a part of a sample, so a measured variant is a commit of its
own (Blake, 2026-11-27: "I don't think it's wise to store actual diffs"). Those commits are kept without letting the
repositories' branches or size grow without bound: a commit a stored record cites lives under the repository's hidden
`refs/measured/*`, kept; work in progress lives under `refs/dev/*`, pruned once it lands; a merged branch is deleted
and an unmerged one is listed for the owner. The store refuses a dirty tree ([the tree identity](#preconditions)).

A tool opens a store at the LABEL of the target that produced what it stores (`@<workspace>//<package>:<target>`,
a folder of the data's `records/`: the store is a durable index of what Bazel's targets produced) and hands it the
SEMANTICS of what it measured -- the inputs its numbers depend on, reduced to identities (a commit, its tree clean,
a binary's manifest or file digest, the cells, the counts, the device's software, the clock lock). A SAMPLE is one file,
named by its run and written once; the KEY is sha256 over its semantics, so the same measurement taken again is another
sample of the same key and a changed input is another key. A sample is the raw output or the
failure, when, how long, and its PROVENANCE (the checkouts by directory name, branch and commit, the run, the host).
Every sample is kept, failures included. The reader computes ratios from comparable members
under the recorded timing protocol.

| label | writer | the semantics | a sample's output |
|---|---|---|---|
| `@fsla//measure:store_static_manifest` | `bazel build //measure:store_static_manifest` (the store step) | the source, the manifest's name (its architecture) and the content digests of the library and warpline's checker | the manifest |
| `@fsla//measure:session.kernel-produce-prefill-h512-t2048`, `@fsla_bench//measure:session.<group>` (a session's own) | the session program (`bazel build --gpu_work //measure:session.kernel-produce-prefill-h512-t2048`, fsla-bench's sessions) | every entry's label, executor, parameters, cells, bundle digest and environment, protocol, process count, timing parameters, claim, clock policy and device facts | protocol, seed, worker order and outcomes, accepted samples by member, process, round and rep, clock readings and bundle manifests |
| `@fsla//measure:memory`, `@fsla_bench//measure:memory.<group>` | the session program's memory pass | every entry's label, executor, parameters, cells, bundle digest and environment, the calls, the machine's devices | isolated setup, eager, graph capture and replay peaks by entry and cell |
| `@fsla//measure:store_oracle_tier` | `bazel build --gpu_work //measure:store_oracle_tier` (the store step) | the instrument, its arguments and the content digests of its tool, the library, the tree and the environment | the counts, the failed cases, the margins; or the refusal, as a failed sample |
| `@fsla_bench//measure:store_diff_<surface>` | fsla-bench's `store_diff_<surface>` over a `diff_verdict` | the content digests of both sides' bundles, the rule and its environment | the verdict per cell and quantity, never a tensor |

Reading across runs is a join, never a parser: `instrument_metrics` is every number every instrument recorded in
long form (run, cell, dotted metric, value), `diff_cells` every stored diff's verdict per cell and quantity, and
`bazel run //:checks.results -- instruments --baseline RUN` is one run's numbers beside another's as deltas; the dashboard
(`--baseline RUN`) renders the same. Which run is the baseline, like which label is the reference, is the reader's.
A result is read from the store (`bazel run //:checks.results -- show`, `history`, `latest`, `instruments`), never from a
terminal print.

`bazel run //:checks.results -- sql "..."` queries every label through a derived SQLite index in the machine's cache
(`history` and `latest` for one label; views flatten the stored outputs: `cells`, `diff_cells`,
`instrument_metrics`, `memory_rows`, `timing_members`, `timing_samples`);
`bazel run //:checks.results -- check` holds every
sample to its label's folder and its key; `bazel run //:checks.results -- commit -m <message>` commits the records, after that
check. Pushing is the owner's act.

## Numerical evidence

Run `bazel build --gpu_work` with the selected store target from a clean, committed checkout.
A completed action can contain numerical failures. Check individual cases and the applicable error
rule before citing a result. The record identifies the source commit and the instrument inputs.

| Target | Evidence |
| --- | --- |
| `//csrc/fsla/src/<kernel>:oracle.store` | Per-cell results of the producer, carry, intra, readout or decode oracle |
| `//csrc/fsla/src/carry_plan/tests:store_plan_numerics` | Exact published plan and range checks |
| `//tests/oracle:store_forward` | FP64, stored operands and production comparisons |
| `//measure/tests:store_forward_numerics` | Production op, projected and full forward cases with per-component error data |
| `//measure/tests:store_forward_sizes` | Seeded centre, extreme shapes and populated decode. Includes the gain-four and one-term centre controls |
| `//measure/tests:store_forward_variations` | Supplemental grids, batches, continuations, gains, read terms and the remaining one-term lengths |
| `//tests/integration:store_graph_numerics` | Captured launch order, replay and state observations |
| `//tests/integration:store_state_stress` | Controlled and seeded chains of 64 folds of 1,024 tokens each |

The forward, planning, graph and stress instruments include the timing bundle digest and environment.
An unbuilt case cannot validate a measured path. For stress, the FP64 recurrence advances continuously
from the dequantized routes and stored values. Each fold advances the same production state in place.
Compare numerator and mass at every boundary. Decode from a copy of the penultimate state to inspect
the final range and its last 64 outputs. Decode one fresh token from the independent terminal fold.
The provisional screen uses 1% relative L2 per component and exact zero at zero reference norm.
This isolates stored-state error. Full prefill validation also requires the production read path.

### Training replay

The training instrument in `measure/tests/training_checks.py` checks the measured phase at full
length. One graph runs with the original input, a zero input and the restored input. Forward
replay must track the changed eager output. Backward and the combined step change the output
gradient and require zero gradients for a zero cotangent. Backward reuses its saved forward.
Each pass checks finiteness and records the number of differing elements and maximum absolute
difference per tensor. Atomic reductions can change addition order even between ordinary calls.

The numerical comparison uses a short sequence drawn from the beginning, middle and end of
the fixture. Eager execution and replay each meet the same per-element stored-operand FP64
bounds. Their mutual difference is bounded by the sum of their allowances. The backward
output is its saved forward. Coverage is representative. Full-length replay diagnostics do
not establish full-length FP64 accuracy.
