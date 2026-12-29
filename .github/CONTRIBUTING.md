# Contributing to FSLA

For a reproducible problem, open a [bug report](https://github.com/fsla-org/fsla/issues/new?template=bug.yml).
The [README](../README.md) describes the supported interface and hardware. Use synthetic inputs and remove
credentials and private paths from reports. Maintainers review reports against the named release or commit.

## Open a pull request

1. Fork the repository, clone your fork and create a branch from `master`. Follow the
   [source setup](../docs/guides/setup.md) through the CPU check. The first checkout check also works without Docker.
2. Read [the repository instructions](../AGENTS.md) and run `python3 tools/agent_rules.py PATH` for the files
   you intend to change. For a design or API change, discuss the proposed contract in an issue first.
3. Add a focused regression test and update the affected docs. Stage new files before testing so the
   graph sees them. For a new top-level path, update [the shipment list](declarations.json).
   Review changed references with `bazel run --nogpu_work //:checks.docrefs -- pending` and accept each
   reviewed document with `bazel run --nogpu_work //:checks.docrefs -- accept DOC`.
4. Run `bazel test --config=gate //...` for the host checks. Commit with the repository hooks enabled.
   Give the change a descriptive subject. Push the branch to your fork and open a PR against `master`.
   Include the reproducer, what changed, tests run and any checks you could not run. Leave device tests
   to an authorized environment if you lack the hardware.

First-time contributors need maintainer approval for the workflow to run.
The [PR check](workflows/contributor.yml) loads the test graph and checks the public bootstrap on a GitHub-hosted
runner. It receives no project credentials. It does not execute the test suite. A maintainer can run the CPU
smoke job manually on `master`. Maintainers review the change, verify the full host gate and arrange applicable
device checks before landing accepted changes on `master`. The [push gate](workflows/gate.yml) checks the landed revision.
