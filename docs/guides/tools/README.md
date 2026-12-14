# `tools/` — the map: what each entry point is, who calls it, and what it records

The tools inventory. Every script under `tools/` is here with one line of what it is, what runs it, and
what it writes; a tool with more to say has its own page beside this one, and a tool without one is fully stated by its
own module docstring. A tool that nothing runs is a tool to delete, so the CALLED BY column is the
column that matters.

**No tool writes a measurement record except through a declared target.** A measurement is a Bazel target of
`measure/BUILD.bazel`: a timing session, or an instrument whose JSON its store target records (`results_store`), and the
tool itself prints or writes `--json`. A tool run by hand prints or writes `--json` and stores nothing; a stored reading
is its target's ([`measurement.md`](../measurement.md#instruments)).

## The build

| tool | what it is | called by | writes |
|---|---|---|---|
| [`build_flags.py`](../building.md) | THE ONE SOURCE of the nvcc flag list | the graph (`bazel/flags.py`) | — |
| `build_record.py` | the build record `_build_config.py`, rule 3 (every architecture a built one) and rule 5 (the vendored tree's pin) | the graph (`bazel/record.py`), `wheels.py` | the record |
| `csrc_stamp.py` | the csrc content hash and the header that compiles it into the binary as the device stamp | the graph's stamp action, `tests/integration/test_build_stamp.py` | the stamp header |
| [`toolchains.py`](toolchains.md) | each toolchain as a named record of the assembler a fatbin is built under | the graph's flags and record (`bazel/flags.py`, `bazel/record.py`) | — |
| [`wheels.py`](wheels.md) | the graph's library of a clean commit, packaged as the pure-Python wheel and the binary plugin | a person, at a release (`bazel run //:wheels`) | the wheels |
| `no_source_build.py` | `pyproject.toml`'s build backend, which refuses a source install by name | pip | — |
| `host_abi.py` | the library's ABI: every symbol version `_C.abi3.so` needs, under the floors of torch's manylinux_2_28 build (glibc 2.28); the pinned GCC's version and sysroot are fsla-devtools' `host_toolchain_test` (`//tests:host_toolchain`) | the graph's `//tests:host_abi` | — |
| `supported.py` | the README's support summary and docs/specs/platform/support.md's contract tables, generated from the contract (`hardware/`) — a REPORT, not a claim | the graph's `//:readme_generated` and `//:support_generated`; a person, after an arm change | the two blocks |
| [`kernels.py`](kernels.md) | THE KERNEL LIST: every device unit the build compiles and every kernel the source defines, derived from the tree | every kernel gate | — |
| `git-hooks/pre-commit` | THE COMMIT'S CHECKS: `bazel/bazel --pre-commit`, the content checks over the staged diff and the checks tagged `commit`, refusing the commit where either fails; the gate is `bazel test --config=gate //...` ([`build-graph.md`](../build-graph.md#checks)) | git, every commit | — |
| `git-hooks/pre-push` | THE PUSH'S TRIPWIRE: `bazel/bazel --tripwire --range` over every commit the push sends ([`build-graph.md`](../build-graph.md#checks)) | git, every push | — |

## The assembled code

The census of the library's instantiations and the same-code check of two builds are warpline's, over the graph's static
manifests (`warpline census`, a `hash` over each kernel's `code`: [`census.md`](../census.md)); the library's line listing and
SASS are warpline's `//:listing`. No tool of this tree reads compiled code.

| tool | what it is | called by | writes |
|---|---|---|---|
| `clang_format.py` | the C++ and CUDA format of `csrc/fsla`: the check over the declared clang-format (`bazel test //csrc/fsla:clang_format`) and its apply (`bazel run //tools:format`), the same binary and `.clang-format` | the gate's lints; `bazel run //tools:format` | the tracked sources of `csrc/fsla`, rewritten to the format |
| `header_selfcheck.py` | every header has its compiled unit: the test over the graph's compile of each header alone (`bazel test //csrc/fsla:header_selfcheck`) | the gate's lints | — |

## The kernels' floors

| tool | what it is | called by | writes |
|---|---|---|---|
| [`bazel/floor.bzl`](../floors.md) | the kernel's floor: a kernel's declarations for warpline's `warpline_run_floor_test` -- each cell's record of its `:time` session (`cell_time`, the member's sample directory) against warpline's floor of the cell's instruction stream (its counters session, priced at `CARD`) at the time's clock, within the project's factor and not under it (`kernel_floor`) | `kernel_floor` next to each kernel: its `:floor` and `:floor.<cell>`, skipped by the gate where no GPU is served | the floor's report, printed |
| [`bazel/measurements.bzl`](../floors.md#a-kernels-measurements) | a kernel's measurements next to it: `:time` one session over its cells, `:inspect` a cell each with its counters session (each session named by the kernel's package and the cell, its kernel read from what ran), `:inspect` a target a clock, and `:sanitize` | `kernel_time`, `kernel_inspect` and `kernel_sanitize` in `csrc/fsla/src/<kernel>/BUILD.bazel` | `:time`'s printed times (`.store` stores them), `:inspect`'s session directory |

`tools/lint/` is its own family with its own page ([`lint.md`](lint.md)): the ratchets, the standards lint and their
baselines, and the coverage declarations (each kernel's `kernel_obligations`, [`coverage.md`](coverage.md)).
