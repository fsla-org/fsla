# `tools/lint/coverage.py` + each kernel's `kernel_obligations` — every kernel, every obligation

THE QUESTION A GATE CANNOT ASK OF ITSELF: which kernels does it cover? Each gate is written against the kernels its
author had in mind, and the inventory that preceded this lint found most of the kernel gates had narrowed to one family
without anyone deciding so (the compiled-code check read one cubin; a hand-written unit list had lost three kernels). This lint
asks the question across all of them, and the ratchet makes the answer hold.

## <a id="declaration"></a>The declaration

Each kernel the source defines ([`kernels.md`](kernels.md)) declares, beside itself, a `kernel_obligations` call in its source package's
`BUILD.bazel` (`bazel/measurements.bzl`, next to `kernel_inspect`: the function's parameters are the obligations, so one left out is Bazel's
refusal of the call), and, per OBLIGATION, how it is met:

| obligation | met by |
|---|---|
| `oracle` | a test grading the kernel against a reference per slot -- an fp64 oracle, or a bit-exact model of a discrete function (the liveness pass) -- through the kernel's `kernel_oracle`, whose carry arms draw every corner of fsla-devtools' `CORNERS` ([the rule](../../rules/kernels/testing.md)) |
| `sanitizer` | the kernel's `:sanitize` next to it, `//csrc/fsla/src/<kernel>:sanitize`: a `kernel_sanitize` of its source package that states the tests to sanitize (`tests = [...]`, run by fsla-devtools' `device_sanitize`) |
| `phases` | a phase ledger the kernel books, and the test or tool that reads it |
| `manifest` | the kernel's CHECK, its package's `:check` (`//csrc/fsla/src/<package>:check`, a `kernel_checks` call in the same `BUILD.bazel`: [`docs/guides/ptxas-signatures.md`](../ptxas-signatures.md): the kernel a presence of its declarations, so a kernel its units do not carry fails it) |
| `stamps` (OPTIONAL: no kernel is required to declare it) | the kernel's coarse marks in its stamped arm, `//:library` ([`measurement/stamps.md`](../../specs/measurement/stamps.md)), for a kernel that has one: its `kernel_checks` allows its stamps' clock reads on its arms at a stamp level (warpline's `clock_read`, `allow("clock_read", ..., where = {"stamp": [...]})`), which its `:check` requires in the stamped arm and refuses in every other. A kernel without a stamped arm leaves it out; it is never owed or exempt |
| `time` | the kernel's `:time` next to it, `//csrc/fsla/src/<kernel>:time`: the `kernel_time` named `time` of its source package, one session over its cells (bazel/measurements.bzl, [`floors.md`](../floors.md#a-kernels-measurements)), each call's host time, GPU time and breakdown |
| `stored` | its `:time` STORED at its label and held by the pinned data, `@fsla//csrc/fsla/src/<kernel>:time`: the record of what was run, which no gate reads ([`floors.md`](../floors.md#the-gate-on-the-tree)) |
| `floor` | the kernel's floor next to it, `//csrc/fsla/src/<kernel>:floor`: its `:time` session's GPU time against warpline's floor of its instruction stream, what its launch executed ([`floors.md`](../floors.md)) |
| `unit` | a unit test of the kernel's components or planner, a file of a package's own `tests/` folder (`csrc/fsla/src/<kernel>/tests/`), or `file::test` (docs/rules/kernels/testing.md) |
| `integration` | a test of the kernel inside its layer, under `tests/integration`; the carry, the planning launch and the intra owe it to the prefill's composition |
| `first_run` | a test tier, a tag of `tests/tier.bzl`'s `TIERS` (`unit`, `oracle`, `integration`), whose tests' Bazel kill timeout bounds the kernel's first device run (docs/rules/testing/first-run.md); owed until the kernel has run on a device |
| `layout` | the swizzle's round-trip test, `file::test` with `round_trip` in its name (docs/rules/kernels/memory-layout.md); exempt where the kernel has no shared-memory tile |

An `owed` entry whose artifact exists (the `:sanitize` of the kernel's package, a unit or integration
test file named for its family) is stale and a finding: the entry is replaced by the pointer, or says what the artifact lacks.

A value is a POINTER (a file, or `file::test`, whose `def` must exist; for `sanitizer`, `time`, `stored` and `floor`, a
target of a source package whose BUILD.bazel makes it (`time`: a `kernel_time` named `time`; `floor`: `kernel_floor`; `sanitizer`: `kernel_sanitize`); for `manifest`, the `:check` of a source package whose BUILD.bazel calls `kernel_checks`; for `stamps`, the root package's target; a stamped run is declared by a pointer alone), `{"exempt": reason}` -- a
stamp kernel has no stream to bound -- or `{"owed": reason}`.

<a id="warpline-setup"></a>**The warpline setup is three of them, and an optional fourth** (Blake, 2026-11-29: "each kernel, not just lab kernels, should
have warpline setup"; "not just the runtime stamps and floor, but also the static manifest, runtime manifest, checkers,
fsla-results store"): `manifest` (the static manifest and its checkers), `stored` (the store) and `floor` (the run-time checkers over the stored runs), and, optionally, `stamps` (the marks behind the switch: Blake, 2026-12-17, "i think it can stay as a mainmtinaned feature, but requiring adoption for all checked in code seems to not be how we are iterating well"). A kernel LANDS with `manifest`: `NEVER_OWED`, so an `owed` entry of it is a finding and only a pointer or an exemption with its reason passes. The
two that need a device are owed until a card has run and the data pin holds the sample.

## <a id="findings"></a>The findings, and the ratchet

One finding per UNDECLARED gap: a kernel no `kernel_obligations` names (at the kernel's own `file:line`), a declared
kernel the source no longer defines, a pointer that resolves to nothing -- a deleted test,
a `:sanitize` its package does not declare, a kernel's measurements that are not declared --, an `owed` entry of a
`NEVER_OWED` obligation, and a `stamps` declaration that is no pointer or whose kernel's family declares no stamped arm's clock reads. `//:ratchet_coverage` gates them, so a new kernel fails the gate until it is declared and a
pointer that breaks fails it. A package whose `kernel_oracle` arms are carry cells that leave a draw of fsla-devtools' `CORNERS` out is a finding (the oracle's corners are cells of its arms, [the rule](../../rules/kernels/testing.md)). A family of the source whose kernel is not built has no declaration; it is a backlog line of its own (printed by the inventory, `bazel run //tools/lint:coverage`) until its kernel lands declared.

OWED entries are the backlog: printed with their reasons and counted, never findings,
because a new kernel necessarily lands owing (no sanitizer yet) and each owed line is a
reviewed line of the declaration. Paying one replaces it with a pointer.

The lint reads the `kernel_obligations` calls and the macro's parameters by AST and imports nothing of fsla's, so it runs where the other commit hooks run.
