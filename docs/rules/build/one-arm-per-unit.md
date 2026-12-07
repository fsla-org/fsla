---
id: build/one-arm-per-unit
rule: One arm a translation unit, generated from the arm list, and an arm unit includes no torch header.
applies-to:
  - "csrc/fsla/**"
  - "bazel/arms.bzl"
enforced-by: //csrc/fsla:ast_grep (torch_include_in_arm_tu), //:lint_standards (check_no_torch_in_arm_tus, check_arm_units_are_generated)
---
## Good

The build emits one unit an arm from the arm list; the dispatch unit alone includes torch's extension header.

## Bad

A family whose kernel is instantiated or launched by a hand-written unit (the family has no arm list, or its `.cu` defines, launches or explicitly instantiates a kernel); two arms in one unit; `#include <torch/extension.h>` in a kernel header an arm unit includes.

## The stated exception: decode

A family whose kernel is built has one generated unit an arm and architecture (`arm_family`'s `unit`, declared when the build runs from its rows file, `arms_file`, which `arms_gen` writes). Decode's kernel is not built, and decode's one hand unit (`decode.cu`) instantiates its arms from the generated selection header. `check_arm_units_are_generated` names the family (`_HAND_INSTANTIATED` in `tools/lint/lint_standards.py`) and nothing else is excepted. The exception ends when decode's kernel is built with a generated unit per arm; a new family is never excepted.
