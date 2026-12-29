---
id: documentation/names-exist
rule: A doc names only paths and identifiers the tree holds, each citation pinned to the content it was read against.
applies-to:
  - "docs/**"
  - "README.md"
  - "AGENTS.md"
  - "measure/README.md"
enforced-by: //:checks.docrefs
---
A citation in code font is a reference `//:checks.docrefs` resolves and pins; a change that moves its target re-reads the sentence and re-pins it (`bazel run //:checks.docrefs -- accept DOC`).

## Good

`fsla/operands/factors.py` writes every level at its aligned width.

## Bad

The old pad kernel (removed) used to pad on the device.
