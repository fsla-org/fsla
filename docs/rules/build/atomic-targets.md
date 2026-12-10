---
id: build/atomic-targets
rule: The Python's targets are written from its imports, and a test's data names the modules it imports and the source directories it reads, never an umbrella label, unless the check reads the whole.
applies-to:
  - "fsla/**"
  - "csrc/fsla/**"
  - "tests/**"
enforced-by: //tools:py_targets_check (fsla-devtools' `py_targets_test`: the Python's targets are written from its imports); `tests/integration/test_units_list.py` holds the hand units' list to the sources; review for the rest
---
The shared Bazel rules (`fsla_devtools/rules/shared/build/`) state the packages and the targets; this page is fsla's reading of them.

## Good

`//fsla/ops:carry` holds `carry.py` and the targets of the modules it imports; a test's `data` names the modules it imports (`//fsla/routing:masks`) and the source directories it reads (`//csrc/fsla/src/carry:sources`).

## Bad

`//:package` or `//:tree` in a test that reads two modules; one `cuda_unit` over every family's dispatch unit; an umbrella label (`//csrc/fsla:sources`, `//fsla:package`, `//:tree`) as a dependency of a test that does not walk the whole of it.

A new import is a target to write (`bazel run //tools:py_targets_check.write`), never a reason to widen the test's data.
