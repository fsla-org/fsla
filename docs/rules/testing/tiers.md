---
id: testing/tiers
rule: Every test is in tests/unit, tests/integration or tests/oracle, under measure/, or in a tests/ subfolder of the package it tests, whose tier is its targets' tag; a tier's non-test modules are its support code; runs are scoped, never a bare tests/.
applies-to:
  - "tests/**"
  - "measure/**"
  - "csrc/fsla/src/*/tests/**"
  - "hardware/kernels/*/tests/**"
  - "hardware/tests/**"
  - "fsla/**/tests/**"
  - "fsla/tests/**"
  - "measure/tests/**"
enforced-by: //:lint_standards (check_tests_tier_directories)
---
A check that does not run the code under test is a lint and lives in tools/lint/. A package's own tests live in its
`tests/` subfolder, a BUILD file of its own beside them: a kernel's oracle pair is `csrc/fsla/src/<kernel>/tests/oracle_pair.py`,
its arms declared in the kernel's BUILD file (`kernel_oracle`); the prefill op, several kernels and no kernel directory,
keeps its pair and arms beside its descriptors (`hardware/kernels/prefill/tests/`). Its unit tests are there too (`csrc/fsla/src/carry/tests/test_carry_fold.py`,
`fsla/routing/tests/test_routing_types.py`, `hardware/tests/test_hardware_registry.py`, `measure/tests/test_bench_provider.py`), each file's targets in that BUILD file through
`tests/tier.bzl`'s `cpu_test` and `device_test`, which take the file from the package they are called in. `tests/unit/` holds the unit tests
that cross packages or test the repository's own machinery (the build graph, the lints, the registry as a whole). The Python package `fsla` and its
subpackages keep theirs in `fsla/tests/`, `fsla/ops/tests/`, `fsla/engine/tests/` and `fsla/routing/tests/`. `tests/oracle/` is the oracle's shared library: the tolerances, the references and the reference's own checks; `tests/integration/` holds what crosses packages.
No Python under `csrc/` or `hardware/kernels/` sits outside a `tests/` subfolder.

Blake (2026-12-09), on one executor with each kernel's pair beside that kernel and tests/oracle/ reduced to a small shared
library: "this is what i want"; on a package's tests in its `tests/` subfolder: "this layout makes sense to me"; on the
integration tests staying in the top-level tests/: "agree integ should stay, by the deinfition of integ".

## Good

`bazel test //... --build_tests_only --test_tag_filters=oracle` (a tier is its tests' tag, `tests/tier.bzl`'s `TIERS`), or one file's target; a kernel's pair in `csrc/fsla/src/carry/tests/oracle_pair.py`.

## Bad

A tests/carry_campaign/ directory; a carry test in `tests/unit/` beside the tests of the build graph; `pytest tests/`; a pair among a kernel's sources, csrc/fsla/src/carry/oracle_pair.py.
