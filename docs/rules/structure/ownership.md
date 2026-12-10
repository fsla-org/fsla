---
id: structure/ownership
rule: fsla owns kernels, their sources, the op's Python and the declarations beside each kernel; a job that runs or judges compiled code or a profile is warpline's, and one the graph's machinery does for every repository is fsla-devtools'.
applies-to:
  - "tools/**"
  - "bazel/**"
  - "measure/**"
enforced-by: //:ratchet_ownership (no code that runs or parses a disassembler, a profiler or SASS text, no `import warpline` outside a Bazel rule helper; its baseline only shrinks); //:checks.stray_files (every tracked file belongs to a target); review: the rest
---
The ownership rule is stated once, in fsla-devtools' page docs/rules/structure/ownership.md: who owns what, and the four consequences (a job in the wrong repository moves to its owner; a wrapper goes and its policy moves to the owner; nothing hand-kept that can be derived; one path). In fsla, before adding a file under tools/, bazel/ or measure/:

- fsla holds the kernels, their sources, the op's Python and the declarations beside each kernel, and nothing generic;
- what reads or judges compiled code or a profile is warpline's, and what the graph does for every repository is fsla-devtools';
- does this already exist in warpline or fsla-devtools? If it does, use it; if its owner lacks it, build it there.

## Good

A kernel's allowed findings are declared beside the kernel; the check that judges its compiled code is warpline's rule.

## Bad

A script in `tools/` that runs `cuobjdump` and counts opcodes, or a wrapper around a warpline command that adds a threshold of its own.
