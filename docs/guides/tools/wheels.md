# Build and verify the FSLA wheels

See [installation](../building.md#wheels) for the user commands. From a clean checkout, set WHEEL_DIR
to a new absolute path outside the repository. Use the same directory for both phases.

```bash
bazel run //tools:release -- host "$WHEEL_DIR"
bazel run //tools:release -- device "$WHEEL_DIR"
```

The host phase runs the normal gate, makes two builds with separate empty output bases and
action-cache reads disabled, compares the artifacts byte for byte, then checks installation.
The candidate is in `wheels/`. The comparison copy is in `repeat/`. The host installation
matrix covers Python 3.11 with CPU and CUDA builds of torch 2.14.0 and Python 3.10 with
torch 2.13.0 and CUDA 13. The manual wheel workflow runs this same host command with
`--driver-optional` for runners without a driver.

The device phase needs a B200. It verifies the candidate against the current commit, queries
the entire test graph for the `release` tag and runs the selection through Bazel. Selecting
labels explicitly includes manual checks that wildcard test patterns omit. The command
submits one comparison batch at a time and lets its CPU verdicts run in parallel. Bazel's
declared batch dependency determines the group. Each standalone device test runs separately.
The command requests fresh comparison batches and test results. A failed test or a missing successful test summary
stops qualification. The build event files for each attempt stay under the output directory.
Neither command creates a tag or publishes a package.

## Contents and provenance

The builder in `tools/wheels.py` checks the clean Git revision, toolchain, version and distributed build record.
It refuses iteration builds and nonempty output directories. Only tracked Python modules directly under declared
runtime packages ship. The plugin also carries the distributed library and its build configuration.
Both wheels include LICENSE and NOTICE, project URLs and exact cross-package pins (the core's pin is conditional
on the cu13 extra). The builder checks the inventory, package metadata, RECORD digests and library identity.
The build manifest records the source commit, proposed tag, build parameters and SHA-256 hashes.
The b200.txt requirements file pins the two versioned URLs by SHA256. SHA256SUMS covers the
wheels, build manifest and requirements file. The release package adds the validation manifest to this list. A manifest identifies a build independently of validation and publication.

## Host checks

Each check verifies both archives against the manifest, checksums and clean source commit before installation.
The short check borrows the graph interpreter's PyTorch directory in a temporary environment. It checks
the core-only error message, then adds the plugin. Supplying both versions instead creates an independent
environment, installs the requested PyTorch build and resolves the local files with pip. The CPU build tests the core alone.
The CUDA checks use the same requirements with local file URLs. The installer runs pip check
and lists the installed packages. These commands need network access for dependencies.
Each check verifies installed runtime bytes against the wheels, imports every public name and runs
the [configuration example](../configuration.md) and CPU reference. CUDA checks also load the plugin and query decode metadata
outside the checkout. No device is used. On a host without a driver, `--driver-optional` permits a reported
skip only for a missing libcuda.so.1. A driver-equipped host must still pass the strict check before release.

## Check staged wheels

Use the same clean commit and wheel directory throughout. The commands below pass the directory
to Bazel as a repository input. The [installed checks](../../../tests/integration/installed.py)
verify both archive hashes, install the pair offline in a fresh sandbox with the graph's pinned
dependencies and compare every runtime file to its archive. The host check runs the FP64 example.
The B200 check also differentiates a stateless batch, checks the input and parameter gradients
and runs stateful prefill, extension, decode and the direct operations. It verifies
the loaded extension and build record paths. The host installation matrix above checks dependency
resolution separately.

```bash
bazel test --config=gate --repo_env=FSLA_WHEEL_DIR="$WHEEL_DIR" --test_output=all //tests/integration:installed_host
bazel test --gpu_work --jobs=1 --repo_env=FSLA_WHEEL_DIR="$WHEEL_DIR" --test_output=all //tests/integration:installed_device
```

The release selection includes integration tests, kernel and composed oracles, the carry
planner oracle, the training reference and device checks, sanitizer tests and the installed device test.
Training covers stateless prefill. Continuation and decode support inference only.
Source tests can carry instrumentation
or a different descriptor set. Keep their results separate from the installed archive checks.
