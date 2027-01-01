# `measure/` — fsla's reading of the central cells, and the timing entries and diff sides over them

The methodology, the instruments and the record are `docs/guides/measurement.md`; the lock rule
is `docs/guides/testing.md`. This file is the map.

**THE CELLS ARE FSLA-DEVTOOLS' (`fsla_devtools.cells`), and there is one registry for every package.** A cell is an
input -- a carry cell's routing amplitudes, gain, values and the state it enters with; a layer cell's hidden states and
values, and the routing and logit gain its layer is built with; a decode cell's one step, its routing at a stated
density, its values and the state it steps from -- with its draw and the regime it proves, every kind in one form
(`fsla_devtools.cells.form.Cell`) and named by its own fields (`carry-alt-k4-256x256-T1024-s26361`,
`layer-alt-entmax1.5-64x64-T2048-w512-b2-s0`, `decode-alt-k4-256x256-carried-h4-s7106`), so a name means one input everywhere it
appears, in fsla and in the libraries fsla is compared against. A cell's routing is stated in `fsla.Routing`'s terms:
the topology, a write entry a level, one read tuple per term. A cell names nothing fsla runs it with. `measure/cells/`
is fsla's reading:

* `cells/__init__.py` — a central cell's record by name (`by_name`), the carry cells by tier (`carry_cells`) and a carry
  cell's draw (`realize`). What the carry kernel is given for a cell is built where it is timed (`subjects.bundle_of`).
* `cells/layer.py` — the FSLA layer a layer cell builds (`routing`: the cell's entries as an `fsla.Routing`; the cell's
  write heads, group, value width and gain), from which the amplitudes are PRODUCED. It is the only way to price the
  producer's own solve or the layer's decoded token. A layer arm's fixture builds each part (the layer, the inputs, the
  produced routes) when the arm first reads it.
* `cells/decode.py` — what the decode step is handed on a decode cell (`step`): its draw as the step's bundle over the
  cell's logical widths, its values and a dense state, empty or holding a carried cell's entry (`seed`).
  Storage uses the cell's explicit order when present. Otherwise the fewest dense parties come first.

The systems measurements use alternating sparsemax (entmax 2) and softmax, with a dense softmax
control. The primary comparison uses gain 2. Gain 1 preserves the initialized weights. The matched gains 0.25, 0.5, 1, 2 and 4 scale
only the routing projection. Compare live digits from the actual produced operands. The forward
oracle uses the 65,536-token centre for isolated U8 error and the 8,256-token, three-level input
for chained prefill. Kernel development fixtures select their own activations and gains.

**`BUILD.bazel`, `entries.bzl` — THE TIMING ENTRIES AND SESSIONS, THE DIFF SIDES, THE INSTRUMENTS AND THE RECORDS'
STORES.** `entries.bzl` declares one `timing_entry` an arm and a cell (`<arm>_<cell>`), timed by devtools' one stopwatch: every
subject of `subjects.py` on every central cell of its kind it takes (`@fsla_cells//:cells.bzl`), each an arm of
`provider.py`'s `timed` in this
tree's bundle (`bundle`: the Python below, the library, the arm tables laid out where `provider.py` reads them), and one
`diff_side` a surface of `tests/oracle/sides.py` (`side_oracle`, `side_producer`, `side_carry-kernel`) in the sides'
bundle. Each `device_session` is a session over entries,
measured and stored by `bazel build`, a device action (`bazel build --gpu_work //measure:session.kernel-produce-prefill-h512-t2048`: the producer launch on the pinned layer cell),
and `memory` covers the forward entries. fsla-bench consumes these entries and sides of two commits as bundles
(docs/guides/measurement.md#bundles). `oracle_tier` is an instrument on the device (`oracle_tier.py`: the oracle battery's
counts, failed cases and margins), and each `results_store` records a build output or an instrument:
`store_static_manifest` the library's static manifests (`//:static_manifest`), `store_oracle_tier` the oracle tier, a
device action, each stored by `bazel build` through the store step (docs/guides/measurement.md#instruments).

**THE RECORDS.** A rule about the machine (`docs/rules/measurement/machine-claims.md`) cites a warpline fact or a stored record, a sample's output by its
path in the data repository. `measure/data.py` finds the pinned data repository every reader takes the records from, its root
handed in by the graph (`FSLA_DATA`).

**`measure/` — the library.** `subjects.py` is the roster: one lean callable per
kernel this line carries, each taking a registry cell and returning the launch to time,
with everything the launch does not pay for built outside the timed callable. The roster
mirrors the oracle roster one for one — a bench roster that does not match the correctness
roster is a roster with kernels nobody measures. The carry subject prepares a plan outside
timing and replays the numerical carry with that workspace. The planner has its own timing
subject. The public prefill op pays for both launches. `provider.py` is fsla's runner: given a central cell
it offers the subjects this binary runs on it, or refuses the cell by a
fact of the cell or the binary, never by its name; each entry runs in its bundle's environment.

**A timing session** runs entries sequentially on one exclusive card at its own clocks.
The `independent/v1` protocol starts a fresh process for each entry and cell on each pass.
Development uses one pass. fsla-bench uses two, reversing the shuffled order on the second pass.
Each worker warms up and stops independently. The session records the samples, observed clocks
and worker outcomes. Each member's time is the median of its worker medians.
See `fsla_devtools.timing.session` and the [measurement guide](../docs/guides/measurement.md#sessions).

```bash
bazel build --gpu_work //measure:session.kernel-produce-prefill-h512-t2048
bazel build --gpu_work //measure:store_oracle_tier
```


## Controlled draws

Every layer fixture seeds its routing, value and output projections independently during setup.
Prompt length and batch size leave all three matrices fixed. A different grid or read-term
count can resize the router while preserving the other two matrices. Prefix and new-token
inputs have separate streams. Compare identical shapes and the same draw protocol when
checking for identical data. The layer's ordinary initialization remains unchanged.

## Prefill backward

Each of `readout_backward`, `carry_backward_read`, `carry_backward_write`, `intra_backward`
and `produce_prefill_backward` owns a `:time_climb`, `:time` and `:oracle.<cell>` in its kernel package.
The two carry scans include planning. Measure `carry_backward_plan` independently under the
same labels for a read consumer and under `:time_write_climb`, `:time_write` and
`:oracle_write.<cell>` for a write consumer. Its oracle checks the logical projection of each
writer's structural mask. The planner owner supplies the record decoder with its first layout.
An owed descriptor refuses timing at setup. Its oracle arm expects that specific missing
kernel and reports the comparison as owed. Once an owner serves a cell, remove its owed
expectation and derive the numerical allowances for that kernel. The initial exact rule
is a diagnostic and grants no numerical error budget. Add the compiled kernel check
as a prerequisite for storing measurements before publishing any timing.

The suite in `backward.bzl` uses registered layer cells. The fast pair varies dense and
mixed routing at the same four-level shape. The full timing suite also includes the partial
third window and longer sequences. `backward.py` prepares saved operands and seeded synthetic
cotangents outside timing. Carry starts with empty boundaries. Intra starts with cleared
destinations and receives a padded BF16 vector cotangent, an FP32 reciprocal and the
denominator gradient. The readout measurement includes publication of that reciprocal. The producer receives supported gradients on each individual use of a solve.
Only the selected bound call is timed. The scans need their planner and no sibling scan.
Each reset clears the output accumulators. The ordinary oracle uses the same seeded layer,
saved operands and cotangents as timing. Each carry scan also has an `:oracle_boundary.<cell>`
case. It starts from a nonempty replay state or a signed state gradient, restores the input
before each launch and compares the resulting boundary alongside the local gradients.
These entries do not measure a training step, state exchange between segments, or peak training memory.

## Whole-layer training

`//measure:training_climb` and `//measure:training` use the same dense and mixed short suite
and full registered layer suite as the backward entries. Each cell has three stateless phases.
All start with one untimed, grad-enabled public call to verify descriptor admission and record
the actual forward traversal and backward scan order.

* `layer_training_forward_stateless` runs a fresh forward with the producer saves and output projection.
* `layer_training_backward_stateless` differentiates the retained setup output on every sample.
* `layer_training_step_stateless` runs a fresh forward and differentiates it once. This measures
  the combined work directly. Both pullbacks use the same seeded output cotangent and request
  the input and parameter gradients with `torch.autograd.grad`. Neither accumulates into
  existing parameter gradients or updates weights.

`//measure:training_memory` uses the standard allocator pass for all three phases. For backward
alone, the retained forward graph is already live in the baseline. Compare the absolute peak
and the incremental allocation separately. The setup inventory lists explicit inputs, parameters
and retained output storage. The allocator sees autograd's internal saves too. The reported strategy
estimates describe live working tensors before allocator rounding. They exclude optimizer state.

The ordinary `//tests/oracle:oracle_training.<cell>` comparison runs one public step on the same
logical inputs and seeded BF16 output gradient over all tokens. Its FP64 reference uses the
observed execution plan. Tests with forced scan orders, perturbed biases and final-window
losses exercise separate stress cases.

Training memory records use `training-peak/v3`. The selected `forward_order`, `backward_order`
and `scan_order` share one geometry. The per-scan estimates describe the chosen backward
traversal at minimum scratch. `workspace_budget_bytes` is the whole-call bound. The reported
`working_memory_bytes` describes the chosen allocations, including any optional scratch.
Measured allocator peaks remain separate.

Missing training descriptors are reported at eager setup.
All three phases use the standard independent timing protocol with CUDA graph replay.
Before admitting a numerical implementation, check replay against eager calls with changing
inputs or cotangents. No training entry uses the inference memory session.

For each zero-context layer cell, the instrument
`//measure/tests:training.fsla.<phase>.<cell>` checks full-size graph replay against eager
execution and records finiteness for the selected phase. Its separate FP64 comparison
applies the layer oracle to early, middle and late inputs gathered into a short causal
sequence. This checks the stored-operand derivative on a representative sequence. It
does not establish long-range numerical accuracy. The matching `store_training.fsla`
target preserves failed admission and numerical results as diagnostics. Require separate
evidence of the forward and the individual numerical components before drawing conclusions.
