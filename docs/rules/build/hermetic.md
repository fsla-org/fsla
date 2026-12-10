---
id: build/hermetic
rule: fsla compiles with fsla-devtools' pinned host toolchain, and the library's symbols stay at torch's manylinux floor; the allowlist `tools/hermetic.json` names each opt-out with its reason.
applies-to:
  - "MODULE.bazel"
  - "bazel/**"
  - "tools/hermetic.json"
enforced-by: //:checks.hermetic, //tests:host_toolchain, //tests:host_abi
---
The shared Bazel rules (`fsla_devtools/rules/shared/build/`) state that every action is hermetic; this page is fsla's toolchain.

## Good

The host C++ toolchain is fsla-devtools' pinned one, registered for every action.

## Bad

An action that runs the machine's gcc or reads a toolkit installed on the machine.
