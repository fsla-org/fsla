---
id: build/bazel
rule: Every BUILD.bazel, .bzl, .bazelrc and MODULE.bazel of this repository keeps the Bazel rules below, which the shared rules (`fsla_devtools/rules/shared/build/`) state once.
applies-to:
  - "**/BUILD.bazel"
  - "BUILD.bazel"
  - "**/*.bzl"
  - ".bazelrc"
  - "MODULE.bazel"
enforced-by: //:checks.starlark_layout, //:checks.aggregates and //:checks.hermetic for the parts they read, and Bazel's own load-time checks of symbolic macros, typed attributes and visibility; review: the rest
---
The rules, each one line:

1. Every directory of buildable files is a package with its own BUILD file; no BUILD file names files in a subdirectory.
2. A target is one module, one source file or one test file, with its direct dependencies only.
3. A run selects targets by tag and package; no target exists only to group others.
4. A package's own tests live in its `tests/` subfolder, with a BUILD file of its own; tests that cross packages stay in the top-level `tests/`.
5. A declaration is an argument of the target it is about, in that target's BUILD file.
6. Nothing is hand-kept that the build can derive; a value computed from the build's inputs uses the build's own selection of them.
7. Every action declares every input and uses no network, no host tool and no host path; an opt-out is declared with its reason.
8. Tools come from pinned toolchains or declared tool targets, never from `PATH`.
9. A target states what it needs (an architecture, a GPU capability), never where it runs.
10. A measurement or report is an action with declared outputs, and anything not a pure function of its inputs is marked out of the cache.
11. A generated file is a build output; one that must be committed is a test plus an update target.
12. Every test states its tier tag and its `size`; `manual` is only for what must stay out of wildcards, with a specific tag saying why.
13. `.bazelrc` holds named configurations and names no machine; a user's overrides are imported last.
14. Repository rules and module extensions fetch by digest, compile nothing on the host and are reproducible.
15. Many similar targets come from one macro call, each generated target named `<name>.<parameter>` and selectable alone; the fan-out is inside the macro, never a comprehension at the top level of a BUILD file.
16. Every macro is a SYMBOLIC macro (`macro(implementation = ..., attrs = {...})`, Bazel 8 and later; the repositories are on 9.3): typed attributes, every target it creates named its `name` or `name` plus a `.`, `_` or `-` suffix, helper targets private unless exported, no `glob()` and no reading of the package inside it (inputs are passed at the call). Existing legacy macros (a `def` that calls rules) are converted. Where the naming rule forces a generated target's label to change, it changes: the renaming is accepted.
17. Visibility is private by default; `//visibility:public` is only for a package's declared exports (what another repository or another package tree is meant to load).
18. A real rule, not a `genrule`, wherever an action runs a tool with its own inputs and outputs; a `genrule` that stays is a one-line transformation of declared files with its binaries in `tools`.
19. Configuration is typed build settings, never `--define`; transitions are few and only at top-level targets.

The shared rules (`fsla_devtools/rules/shared/build/`) state each rule once, with its Good and Bad examples, and are shown beside this page; they are the one statement if the two ever differ.

In this repository the rules govern the wrappers of fsla-devtools' macros (`bazel/private/wrappers.bzl`), the kernels' declarations (`bazel/checks.bzl`, `bazel/measurements.bzl`, `bazel/floor.bzl`, `bazel/oracle.bzl`), the test tiers (`tests/tier.bzl`), the arm families (`bazel/arms.bzl`) and the CUDA rules' macros (`bazel/cuda.bzl`), every BUILD file, `.bazelrc` and `MODULE.bazel`. Packages are visible to the repository's packages (`//:__subpackages__`) and to nothing else but the exports another repository loads: the lock (`requirements.lock`) and the Python packages `fsla/` the generator of fsla-devtools' `py_targets` writes. A kernel's `:time` is one device session over its cells (`kernel_time`), and each cell's record of it, `:time.<cell>`, takes the macro's visibility, which the cell's `:floor` reads beside the cell's counters session (`kernel_inspect`'s `:inspect.counters`, the same visibility). Four functions of the `.bzl` files are no macros: `allow`, `bound` and `arm` return the JSON text of a declaration, `kernel_obligations` makes no target (`tools/lint/coverage.py` reads its call), and `tree_part` of `bazel/python_tree.bzl` is the call `py_targets` writes into each `fsla/` BUILD file; `timing_entries` and `diff_sides` of `measure/entries.bzl` stay functions because the bundle's entries and sides are named by their labels (`produce_<cell>`, `side_<surface>`), which fsla-bench reads.

## Good

```
kernel_floor(name = "floor", visibility = ["//:__subpackages__"], cells = ["carry-alt-k4-256x256-T65536-s6276"])
```

## Bad

```
[genrule(name = "%s_facts_header" % kernel, cmd = "...") for kernel in KERNELS]   # a comprehension over a tool's action
```
