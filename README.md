# FSLA — Factored Sparse Linear Attention

FSLA is linear attention whose **feature map is a product of per-level coefficient vectors**. A head has levels
`l = 1..D` of width `b_l`; a token's query and its key are each a vector of coefficients per level, and the feature
a token reaches at a leaf is the product of one coefficient from every level. The recurrent state therefore has
`N = prod(b_l)` features, tens of thousands for two levels of 256, while a token's features cost `sum(b_l)` numbers to
carry. The levels can be sparse (entmax, sparsemax), which gives exact zeros that the producer declares as **masks**
beside the coefficients; the kernel's work follows the live digits, not `N`. That is what makes a feature map this
large usable, where dense linear-attention kernels hold the feature dimension to the hundreds. The state has a fixed
capacity chosen by the topology; it is not a cache that grows with the sequence.

The executable definition is an fp64 oracle (`fsla.naive_fsla`); the kernels are optimizations of it, never a second
definition ([`docs/specs/semantics/recurrence.md`](docs/specs/semantics/recurrence.md)). This repository is the kernels, the layer around them,
and the evidence for both. The API keeps the word "routing" in its names (`fsla.Routing`); the
construction is factored sparse linear attention, not a router.

Paper: *(link on publication)* · Citation: [below](#citation)

## Building on it

**The model.** A kernel is its contract: the interface, the op, the descriptors and the tests, in `csrc/fsla/src/<kernel>/` and
`fsla/ops/<kernel>.py`. The contract is the same on every architecture. A kernel's implementation for an architecture family is
`csrc/fsla/src/<kernel>/<family>/`, and no family's directory reads another's. An instruction that differs between families is an
atom (`csrc/fsla/src/common/atoms/<concern>.cuh`), its body a family's where it differs; a size is the plan's; what the computation
is stays one fp64 oracle (`fsla.naive_fsla`) that every implementation is held to
([`docs/specs/kernels/families.md`](docs/specs/kernels/families.md)).

**What is enforced.**

| property | stated by | enforced by |
|---|---|---|
| Closed world: only built architectures compile and load, no PTX ships, an unknown GPU is refused | [`docs/specs/build/closed-world.md`](docs/specs/build/closed-world.md), [`docs/specs/platform/targets.md`](docs/specs/platform/targets.md) | the record action (`tools/build_record.py`), `//:library_checks.closed_world`, and `check_arch_table()` in `csrc/fsla/src/common/arch_runtime.cu` |
| Arms come from the descriptors through each family's matcher; adding an arm is adding a descriptor, and a descriptor no arm covers fails the build | [`docs/specs/interface/descriptors.md`](docs/specs/interface/descriptors.md) | `arms_gen`, which evaluates each matcher over the contract |
| One arm is one translation unit, generated from the arm list | [`docs/rules/build/one-arm-per-unit.md`](docs/rules/build/one-arm-per-unit.md) | `//csrc/fsla:ast_grep` and `//:lint_standards` |
| A call outside the contract, or one a kernel does not serve, is refused by name before any launch | [`docs/specs/interface/descriptors.md`](docs/specs/interface/descriptors.md), [`docs/rules/interface/seam-refuses.md`](docs/rules/interface/seam-refuses.md) | the call's descriptor, built and checked before the launch; the refusal is `fsla.ops._ext.KernelNotBuilt` |
| Every kernel holds every obligation (oracle test, sanitizer, `:check`, floor, timing entry) or says why not | [`docs/rules/kernels/checklist.md`](docs/rules/kernels/checklist.md) | `//:ratchet_coverage`, reading each kernel's `kernel_obligations` |

**Adding a family** changes only the new family's files and the declarations that name it; no other family's files move
([`docs/specs/kernels/families.md`](docs/specs/kernels/families.md#adding-a-family),
[`docs/guides/implementing-a-kernel.md`](docs/guides/implementing-a-kernel.md)). In order:

1. The device part, `hardware/parts/device/<family>_<sm>.json`, which puts the architecture in the built set; then `bazel run //:flags_update`.
2. The family's card (`CARD` in `bazel/floor.bzl`).
3. For each kernel it implements, an approved implementation spec, `docs/specs/kernels/<kernel>/<family>.md`.
4. The implementation, `csrc/fsla/src/<kernel>/<family>/`: its sources, atoms, `arms.bzl` (the arm key and the kernel pattern) and tests.
5. The family in the kernel's `impls`, the kernel in `KERNELS` (`bazel/arms.bzl`), and its matcher in `CONTRACT_FAMILIES`.
6. The descriptors it serves, `hardware/kernels/<op>/descriptors/<family>_*.json`; a context not yet served is an owed descriptor.
7. The kernel's oracle, time, floor and obligations, then `bazel run //:support_update` and `bazel test --config=gate //...`.

What is built and served is the generated table under [Supported configurations](#supported-configurations); a call outside it is
refused by name, and the fp64 oracle stands.

## What the interface looks like

Two levels. **The layer** declares its levels and does everything. **The op** takes what a producer made: factors,
values and the prefill's masks, and the state. Masks are the prefill's data: decode takes none (it ballots the digits
it loads), and the prefill takes its mask as the caller's guarantee that a row is zero where its bit is 0, beside its own `density` input (a uint8 `[B, H_w, 1 + G, D]`, one matrix per sequence and write head, a byte `b` the share `(b + 1) / 256` of a level's digits live, 255 every digit),
which the library's helpers build
([`docs/specs/interface/masks.md`](docs/specs/interface/masks.md)). A call builds its descriptor from the call's
facts and the device's; the descriptor, never a runtime configuration, picks the arm. The op is agnostic to activations: no activation
reaches it. The producer implements a set of them and a layer's configuration selects one. Anything outside the built
envelope is refused by name rather than routed to a slower path: there is no fallback.

The layer takes and returns `torch.bfloat16` hidden states for both prefill and decode.
Other input dtypes raise `TypeError` before planning or updating the continuation, even under autocast.

The routing is declared once: the topology (the level widths), one flat nonnegative activation a write level, and the
read side's activations, one tuple per term. A `fsla.tied()` entry uses the write routing on that level.
Each head has one read. Its G terms contribute their scaled numerators and masses to a single ratio, so the
output projection takes one value vector per head. The first-class configuration is the alternating scheme: at
each level one side is entmax and the other softmax, alternating by level.

```python
import torch
import fsla

# two levels of 256 digits: N = 65,536 features; level 0 sparse on the write side, level 1 on the read side
routing = fsla.Routing(topology=(256, 256),
                       write=fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax())),
                       read=(fsla.RoutingTerm((fsla.softmax(), fsla.entmax(1.5))),))
layer = fsla.FSLA(routing, hidden_size=1024, num_heads=8, d_v=64, layer_idx=0).cuda().eval()

cont = fsla.LayerContinuation(state=layer.new_state(batch=B, device="cuda"))
with torch.no_grad():
    y, cont = layer(prompt, continuation=cont)  # [B, T, 1024]
    y, cont = layer(token, continuation=cont)   # [B, 1, 1024]
```

If prefill planning raises `fsla.InfeasibleStrategy`, this layer has left the supplied state untouched.
You can adjust the bounds and retry. If execution fails after it starts, discard or restore the state
before retrying. See [execution](docs/specs/interface/execution.md) for the working memory budget.

The same call through the op: the producer makes a call's factors, values and masks (`produce_prefill`, `produce_decode`), and each call takes only its
inputs. A call builds its own descriptor and workspace inside; there is no plan object.

```python
import torch
import fsla
from fsla.ops.produce import produce_prefill, produce_decode
from fsla.routing.projection import ProducerWeights

H, hidden, d_v = 8, 1024, 64
x = ...                                        # [B, T, hidden], CUDA, torch.bfloat16
weights = ProducerWeights(
    route_W=torch.randn(H, routing.columns(), hidden, device="cuda", dtype=torch.bfloat16) * hidden ** -0.5,
    route_bias=None,                           # Routing(bias=False)
    gain_bias=torch.zeros(H, routing.gain_columns, device="cuda", dtype=torch.float32),
    v_W=torch.randn(H * d_v, hidden, device="cuda", dtype=torch.bfloat16))

# Complete the last 64-token tile with zero rows that leave state unchanged.
routes, values, masks, density = produce_prefill(x, routing, weights, whole_tiles=True)
state = fsla.dense_state(routing, batch=x.shape[0], write_heads=H, d_v=d_v, device="cuda")
y, state = fsla.prefill(routes, values, masks, density, state=state)
y = y[:, :x.shape[1]]

# decode: the decode producer's bundle and raw bf16 values, no masks
routes, values = produce_decode(x_token, routing, weights)  # x_token: [B, 1, hidden]
y, state = fsla.decode_step(routes, values, state)
```

The masks' layouts: **prefill**, int32 `[B, H, ceil(T / 32), width_l]` per level and side, token-packed (bit `t % 32` of
word `t // 32` is token `t`'s liveness of that digit); decode takes none. A level-side whose activation cannot make exact zeros (softmax) has no mask: its entry is absent (`None`), and absent means dense, every digit of every token live.
`fsla.naive_fsla` is the oracle, shipped in the wheel so a suspected numerical problem can be checked on your own
shapes with no checkout. The contract in full is [`docs/specs/interface/op.md`](docs/specs/interface/op.md).

## Building and testing

Bazel is the one entry point: there is no source install (`pip install .` refuses), and no tool is run by hand.
Setup of a machine and a checkout is [`docs/guides/setup.md`](docs/guides/setup.md).

```bash
bazel --machine init                      # set up the machine, wire the commit hooks
bazel run //:dev_env                   # the checkout's venv
bazel --machine check                     # every dependency, one row each
bazel run //:library                   # build the extension for the built architectures
bazel run //:wheels                    # the two wheels (fsla, fsla-cu13) of a clean commit

bazel test --config=gate //...         # the checks: lints, docrefs, the committed generated files, the CPU tier
bazel test //... --build_tests_only --test_tag_filters=unit,-gpu   # each unit's public contract, no device
bazel test //... --build_tests_only --test_tag_filters=integration,-gpu   # the integration files that need no device
bazel test --gpu_work //... --test_tag_filters=unit,gpu                  # the unit tier's CUDA rows
bazel test --gpu_work //... --build_tests_only --test_tag_filters=oracle      # kernels against the fp64 oracle
bazel test --gpu_work //... --build_tests_only --test_tag_filters=integration # composition: the layer, dispatch
bazel build //:static_manifest         # every instantiation's rules, registers and spills (warpline's census: docs/guides/census.md)
```

The build is ahead-of-time and closed-world: a pinned assembler, `code=sm_XX` only (no PTX, so nothing is
JIT-compiled for a device nobody measured), and gates on every build ([`docs/guides/building.md`](docs/guides/building.md),
[`docs/guides/census.md`](docs/guides/census.md)). The three test tiers (oracle, integration, unit) are described in
[`docs/guides/testing.md`](docs/guides/testing.md); never run `pytest tests/` unscoped.

Requirements: Python 3.10 or newer, torch 2.13 or newer built for the toolchain's CUDA major, a GPU of a built architecture (Blackwell today).

## Supported configurations

This table is **generated** by `tools/supported.py` from the contract (`hardware/`: every run-time context FSLA accepts, which the build
guarantees an arm for) and the architectures the build produces; the gate fails if it drifts. Change the contract, not the table.
Every fact of every kernel's contract, value by value, is [`docs/specs/platform/support.md`](docs/specs/platform/support.md).

<!-- BEGIN GENERATED: tools/supported.py -->
| Kernel | Card | Depth | Level width | Value width (d_v) | Activations | Toolchain | Status |
|---|---|---|---|---|---|---|---|
| `decode` | B200 (`sm_100a`) | 1 to 4 | 16 to 256 | 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128 | -- | CUDA 13.5 | built |
| `prefill` | B200 (`sm_100a`) | 1 to 4 | 16 to 256 | 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128 | -- | CUDA 13.5 | built |
| `produce_decode` | B200 (`sm_100a`) | 1 to 4 | 1 to 256 | 2 to 256 | softmax, entmax 1.5, entmax 2 | CUDA 13.5 | built |
| `produce_prefill` | B200 (`sm_100a`) | 1 to 4 | 1 to 256 | 2 to 256 | softmax, entmax 1.5, entmax 2 | CUDA 13.5 | built |
<!-- END GENERATED: tools/supported.py -->

An architecture that is not built refuses to load. Bringing one up is a measurement:
[`docs/guides/bringup.md`](docs/guides/bringup.md).

## Repository layout

| path | what lives there |
|---|---|
| `fsla/` | the Python package: the oracle, routing, the layer, the state, the engine's plans and graphs |
| `csrc/fsla/` | the CUDA kernels (decode, the producer, the carry, the intra) and the code they share |
| `tests/` | `oracle/`, `integration/`, `unit/` |
| `measure/` | the cells, the timing subjects and the perf-cell rows |
| `tools/` | the gates, the toolchain pins and the generators (`tools/supported.py` writes this README's support summary and docs/specs/platform/support.md's contract tables) |
| `bazel/`, `BUILD.bazel`, `MODULE.bazel` | the build graph |
| `docs/` | the documents: `rules/`, `specs/` and `guides/` ([`docs/README.md`](docs/README.md)) |

Start with [`docs/README.md`](docs/README.md) (the map of the rules, specs and guides),
[`docs/specs/interface/op.md`](docs/specs/interface/op.md), and
[`docs/guides/measurement.md`](docs/guides/measurement.md) for how anything here is measured. A contribution that changes a kernel
starts from [the rules](docs/rules/kernels/process.md) and warpline's hardware facts.

## Related repositories

| Repository | What lives there |
|---|---|
| [`fsla-devtools`](https://github.com/fsla-org/fsla-devtools) | the tools every FSLA repository shares: the build system front door, the central cells, the timing system |
| [`warpline`](https://github.com/fsla-org/warpline) | the SASS checker, the stamped run's recorder and readers (an optional run), the stamp header the library's stamped variant includes, and the hardware facts |
| [`fsla-bench`](https://github.com/fsla-org/fsla-bench) | the benchmarks and the measurement suite |
| [`fsla-results`](https://github.com/fsla-org/fsla-results) | the measurement records every reported number is read from |
| [`chromatic-recall`](https://github.com/Blakexx/chromatic-recall) | recall tasks whose difficulty is a certified number (the chromatic number of the contract's conflict graph); the research harness for what a state of a given size can recall |
| [`fsla-zoology`](https://github.com/Blakexx/fsla-zoology) | a fork of HazyResearch/zoology carrying our PR-ready fixes and the FSLA mixer |
| [`flash-linear-attention`](https://github.com/Blakexx/flash-linear-attention) | a fork whose `fsla` branch holds the FSLA layer and HF model over this package |
| [`fsla-paper`](https://github.com/Blakexx/fsla-paper) | the paper |

## Citation

```bibtex
@misc{fsla,
  title  = {Factored Sparse Linear Attention},
  author = {Bottum, Blake},
  year   = {2026},
}
```

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
