# Source development

For an installed wheel, start with the [README](../../README.md). The commands below build from
a Git checkout on Linux x86-64. Use an ordinary account with Git, Bash, Python 3.10 or newer,
HTTPS access to public repositories and package archives, and a writable home directory.
A GitHub source ZIP lacks the index and commit identity used by the build and wheel packaging.

## Check the public checkout

Use your fork's URL if contributing. Run all Bazel commands at the checkout root.

```bash
git clone https://github.com/fsla-org/fsla.git
cd fsla
python3 bazel/bazel --bootstrap
export PATH="$(python3 bazel/bazel --bootstrap --bin-dir):$PATH"
python3 tools/agent_rules.py .
bazel query --nogpu_work --lockfile_mode=error 'tests(//...)'
```

The query loads the test graph, including `//fsla/tests:test_api_contract`. It needs neither Docker
nor a GPU. The bootstrap fetches the public fsla-devtools commit in `MODULE.bazel`, checks the
Bazelisk download and links `bazel` in the user's bin directory. Keep that directory first on PATH
in each new shell. Bazelisk verifies the version in `.bazelversion` against the digest in `.bazeliskrc`.
The module and lockfiles provide the other public pins, including Warpline and the results archive.
A fresh home uses these pins without sibling checkouts, a devtools override or account credentials.

## Test on the CPU

Use Docker Engine with access to the daemon and support for the worker's Linux sandbox and
unprivileged user namespaces. Installing Docker and enabling namespace support may require an
administrator. Run these commands as your regular user. They require no NVIDIA driver, local
CUDA toolkit, provider credentials, clock configuration or measurements store.

```bash
mkdir -p "$HOME/.cache/fsla/nativelink"
bazel test --config=gate //fsla/tests:test_api_contract
bazel test --config=gate //...
```

The first test checks the API on the CPU. The full host gate builds the kernels and runs host
tests, skipping device-only targets. Both use the pinned Python environment, including torch
and CUDA packages. Budget several gigabytes of downloads. For a full build, plan for 4 CPU cores,
16 GiB RAM and 100 GiB of free disk as a starting point. The default disk guard checks for
30 GiB free **before** a build, test or run. Leave additional room for downloads, the Docker
image, caches and output bases. See [disk and cache settings](build-graph.md#front-door).

The default router starts a local worker in Docker and expects its cache directory to exist.
The host agent coordinates workers and locks. Both can run without elevated privileges.
The worker persists between builds. On a dedicated machine, `bazel --router stop` retires it.
For a failed download, check HTTPS access and retry with the same pins. If the sandbox cannot
create a namespace, check the host's container and namespace policies with the administrator.

## Before committing

Review [the tracked Git hooks](../../tools/git-hooks/) and enable them in a fresh clone.

```bash
git config --local core.hooksPath tools/git-hooks
```

The commit hook checks staged content and runs Bazel tests tagged `commit`. The push hook checks
outgoing patches. [Contributing](../../.github/CONTRIBUTING.md) covers the public PR path.
The optional [Claude](../../.claude/settings.json) and [Codex](../../.codex/hooks.json) session hooks
print the resumption instructions from [AGENTS.md](../../AGENTS.md) on resume or compaction.
Bootstrap does not install editor or agent settings.

## Optional developer environment

The CPU checks above use the defaults in the absence of a dev config. The
[machine commands](tools/dev.md) manage a developer's profiling tools, checkout environments and machine configuration.
`bazel --machine init` writes detected settings, installs the pinned Nsight Systems tool and
configures hooks in the repository's checkouts. It writes a shared pre-commit guard in the
Git directory. Review any existing hooks first. Its final check reports a missing checkout
environment on first setup. After installation, run `bazel run --nogpu_work //:dev_env` in the
checkout to create that environment, then `bazel --machine check` to review the machine settings.

Use `bazel --worktree add <path> <ref>` for additional checkouts and `bazel --worktree remove`
to remove a merged worktree and its output base. The build's worktree maintenance can remove
clean, unoccupied worktrees it created once their commits have landed. Keep independent work
on a branch. See the [testing guide](testing.md) for test selection and the [measurement guide](measuring.md)
for performance runs. Use device targets only with authorized access. GPU workers need a suitable NVIDIA driver and container
runtime. Clock locking and machine-wide resource controls can require administrator setup.

### <a id="the-build-limit"></a>The build's limit: one server, or the machine's slice

The dev config's `machine.build_limit` selects how to share the build budget. The default leaves
two CPUs for other work, with at least one CPU available to the build. The memory budget reserves
an eighth of RAM or 2 GiB, whichever is larger, then splits the rest between the worker and Bazel.

* **"server"** (the default; a rented box, CI): each Bazel server is told the budget and nothing
  is set up. The front door refuses a command while another server on the machine is building, and names "machine".
* **"machine"** (a desk where several checkouts build at once): every server runs inside the systemd user slice
  `fsla-build.slice`, whose limits are the budget, so the sum over every server is the kernel's to hold. It depends on
  the environment -- cgroup v2 with the memory and cpu controllers delegated to the user's systemd manager -- and its
  one-time setup is root's, both lines read at WSL's next start (`wsl.exe --shutdown` from Windows):

  ```ini
  # /etc/wsl.conf
  [boot]
  systemd=true
  ```

  ```ini
  # /etc/systemd/system/user@.service.d/delegate.conf (systemd 249 delegates only pids and memory to a user)
  [Service]
  Delegate=cpu cpuset io memory pids
  ```

  Then `"build_limit": "machine"` in `readers/machine.json` and `bazel --slice` (the front door's command), which writes
  `~/.config/systemd/user/fsla-build.slice` from the machine's budget, reloads the user's manager and starts the slice.
  `bazel --machine check` holds every piece -- systemd running, the user manager answering, the controllers delegated, the
  slice installed with its limits in force, every live Bazel server inside it -- and names the fix of each that is
  missing. The front door starts each workspace's server in a scope of the slice and restarts one it finds outside.
### <a id="the-devices"></a>The machine's devices: chosen, never detected

What every device tier, lane and device instrument run on this machine is keyed on (its execution platform's
`gpu_devices`) is `machine.devices` in the dev config's `readers/machine.json`: each GPU's `name`, `uuid`, `driver`, `compute_cap` and `memory_mib`, as nvidia-smi names them. The graph
never runs nvidia-smi (the front door writes the identity into this machine's platform from the config alone); `bazel --machine
check` holds the config to the driver and, on a mismatch, prints the exact `"devices": [...]` line to set. A desk
sets it once and again when its driver moves; a rented box's image or provisioning writes it from the
instance's GPU. A machine with no GPU leaves it unset, and a device tier there is skipped (refused, asked for by name).

## The linker

`mold` is THE extension's linker unconditionally (Blake, 2026-08-28), no fallback to `ld.bfd`/`ld.gold`. The graph
fetches the pinned release itself (`@mold`, by fsla-devtools' `pins/mold_pin.json`'s digest) and links with it, so every
machine links with the byte-identical binary and no machine installs one.

## Per-checkout Python environments

Each checkout needs its OWN `fsla` (its own library, matching its own commit), but installing the whole
`requirements.lock` for every worktree is minutes of identical bytes. The graph composes the environment from the
lock's wheels, held once in the shared repository cache (docs/guides/build-graph.md#environment), and `bazel run //:dev_env`
writes each checkout a venv over the composed tree in its output base, `venv-<checkout>` beside the checkout ([`docs/guides/tools/dev.md`](tools/dev.md)). It holds the
invariants that make it safe:

- **It is the environment's interpreter**: the venv is made on the environment's Python (rules_python's), so the
  packages it names are the ones that interpreter's ABI selected.
- **The `.pth` order puts the checkout first**: `site.py` reads `.pth` files in filename order, so the checkout's
  `fsla` and the fsla-devtools its front door runs (its pin's checkout under the build cache) resolve before the
  environment's copy of anything with the same name.
- **Nothing is installed into it**: its packages are the environment's, and its bin carries the environment's
  commands, so an activated venv has `ruff`, `pytest` and the rest; the checkout's library is the one
  `bazel run //:library` copies into it.

`bazel --worktree add <path> <ref>` adds the worktree, refused past the machine's cap on live worktrees
(fsla-devtools' worktree tool, [`docs/guides/tools/dev.md`](tools/dev.md)); run `bazel run //:dev_env` in it when an
interactive Python session is wanted. Verify from inside the worktree: `python -c` puts its own working directory first
on `sys.path`, so a check launched from another worktree imports that worktree's `fsla`.

## Building the libraries

```bash
bazel build --nogpu_work //:library //:library_distributed
bazel build --nogpu_work //:static_manifest
```

The development library includes extra descriptors and instrumentation. The distribution library
goes into the CUDA wheel. See the [build guide](building.md) for packaging and
[the census](census.md) for the compiled kernels' resource use. These commands run on the CPU.

## <a id="the-tools"></a>The developer's tools, and why

Every tool a developer needs is pinned, and every tool outside the graph is a pin of the dev setup. The developer's own
tools (`.github/machine.json`'s `tools`) are one pin each, which init installs into its own versioned folder under
`machine.tools_dir`, one copy a machine; each checkout's venv
links them (`bazel run //:dev_env`), so an activated venv has them first on PATH and the system's own tools are
untouched. The environment's developer commands come with
`requirements.lock`, on the same venv's bin. The tree's own code reaches a pinned tool by its pin or recorded path; a
check finds the environment's commands (ast-grep, ruff) on the PATH the graph or the venv sets, which is the
environment's own. THE GAP: the rows sourced from the OS's packages are the host OS's own, which init does not
install.

| Tool | Source | Role |
|---|---|---|
| the CUDA toolkit: `nvcc`, `ptxas`, `cuobjdump`, `nvdisasm`, `cu++filt`, `compute-sanitizer` | fsla-devtools' `pins/cuda_toolkit_pin.json` (NVIDIA's redistributable components, by the manifest's digest), fetched by the graph as `@cuda_tools` and read through `FSLA_CUDA_HOME`; on no PATH (torch takes its toolkit from the nvcc on PATH without following links) | the ratified toolchain (`docs/guides/building.md` rule 1, `cu13`: CUDA 13.5, V13.5.37) for every tool outside the graph's own rules; the same copy is the test tiers' and the binary gates' |
| `mold` 2.42.0 | fsla-devtools' `pins/mold_pin.json`, the graph's `@mold` | the extension's only linker |
| Nsight Compute 2026.4 | fsla-devtools' `pins/nsight_compute_pin.json` (NVIDIA's redistributable component at the toolkit's manifest, by digest), declared by warpline, which resolves it in the graph | the profiler every profiled run takes: a kernel's `:inspect` |
| Nsight Systems 2026.5 | fsla-devtools' `pins/nsight_systems_pin.json` (NVIDIA's redistributable component at the toolkit's manifest, by digest), init | timelines |
| `ast-grep`, `py-spy`, `clangd` 22, `clang-format` 19.1.7 | `requirements.lock` (the environment) | structural code search; live Python profiling; the editor's language server, at the pinned clang-tidy's LLVM major; the formatter `.clang-format` names (the graph's own copy, `//bazel:clang_format`, is what `bazel run //tools:format` and the format check run) |
| `graphviz`, `sqlite3` | a host's own | dependency rendering, the store's record index inspection |
| `universal-ctags` | a host's own | cross-referencing the `csrc/` tree |
| `jq`, `fd` (via `fd-find`) | a host's own | the shell one-liners this repo's own docs use |
| `clang-tools-14` (clang-query) | a host's own | AST queries the lints and an author use; clang-tidy is the graph's pinned one (`@clang_tidy`), run by the unit lints |
| Python 3.11.13, `requirements.lock` | the graph's environment (`@fsla_env`, the lock generated by `uv pip compile`, see `requirements.in`'s header), each checkout's venv over it (`bazel run //:dev_env`) | the tree's one Python environment, the tests' `pytest-timeout` and `hypothesis` among it |
