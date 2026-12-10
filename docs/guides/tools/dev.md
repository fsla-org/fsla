# The dev environment, set up and checked by fsla-devtools' machine commands

`docs/rules/structure/self-contained.md`. The commands that set a machine up for this tree, check it and describe it are
fsla-devtools', for every repository: the front door's `bazel --machine init|check|show|get|clock`, and `bazel run //:dev_env`
for this checkout's venv, which needs the graph's environment (fsla-devtools' guide to the machine's commands). The settings they
write and read are the dev config (fsla-devtools' `fsla_devtools.config`).

    python3 bazel/bazel --bootstrap          # the pinned bazelisk and `bazel` (fsla-devtools' bootstrap), before any target
    bazel --machine init [--force]
    bazel --machine check
    bazel --machine show
    bazel --machine get <section.key>
    bazel --machine clock --mhz 1665
    bazel run //:dev_env                     # dev-env, given the checkout and the graph's environment
    bazel --worktree remove                  # this worktree, its output base first (fsla-devtools' worktree tool)

**This tree's part** is its declaration, `.github/machine.json`, which the commands read: the tracked hooks' directory
(`tools/git-hooks`: each checkout's `core.hooksPath` and its pre-commit hook, which runs the content checks -- the gate is
`bazel test --config=gate //...`), the developer's pinned tools (Nsight Systems), the toolkit the graph fetches (`@cuda_tools`: `check`
holds its nvcc to fsla-devtools' `pins/cuda_toolkit_pin.json`; Nsight Compute is warpline's, which a kernel's `:inspect`
session runs by default), where the build leaves its output (`.bazel/bin`, whose `fsla_cu13` a checkout's venv finds) and the packages the venv must
import (`fsla` from the checkout, `torch` from the graph's environment). `//:dev_env` is a `tool_run` of fsla-devtools'
`fsla_devtools.machine` module, handed the checkout, the environment and its interpreter and uv.

<a id="action-hooks"></a>
**The action-hook dispatcher** (fsla-devtools' `fsla_devtools.hooks.dispatcher`, installed as `~/.claude/hooks/repo_hooks.py`; an
action hook; the hooks, the manifest and what the dispatcher trusts: [`lint.md`](lint.md#action-hooks)). A rule enforced by a hook holds only
in a session that fires it, and a session may start in any checkout, so `init` installs the one generic dispatcher at the user level and
`check` has a row that it is current, wired and rooted. The roots it may run code under are `workspace.hook_roots` (null: this
repository's checkouts and `workspace.worktrees`); `~/.claude/repo_hooks_roots.json` is derived from it on every `init` and never edited
(`docs/rules/structure/self-contained.md`: one location). `init` does nothing where `~/.claude` is absent.

**Making a worktree** is fsla-devtools' worktree tool, through the front door: `bazel --worktree add <path> <ref>`
(`fsla_devtools.disk.worktrees`), which refuses past the machine's cap on live worktrees (`front_door.worktree_cap`, 16, across every
FSLA repository), naming the clean, merged ones to remove. Run `bazel run //:dev_env` in it when an interactive Python session is wanted
(its venv and commit hooks). Never a bare `git worktree add`: its commits are refused until `bazel run //:dev_env`, and it bypasses the cap.

A worktree is never made or removed with a `git worktree` typed by hand: the action hook (`.claude/hooks/graph_only.py`) refuses it and names
this tool. **Removing a worktree** is the same tool's, through the front door, beside the create: `bazel --worktree remove` run in a
worktree removes that one -- its Bazel output base expunged first (`bazel clean --expunge`), then the checkout
(`git worktree remove`) -- and `bazel --worktree remove <path>` another; it refuses a dirty or unmerged worktree unless
named with `--force`, and never removes a main checkout. It starts no Bazel build, so the free-space floor never refuses
it ([`build-graph.md`](../build-graph.md#front-door)); `bazel --worktree list` shows every worktree's state. The
worktree's venv (`venv-<name>`) is left beside it; a worktree made again under that name gets it replaced by its
`bazel run //:dev_env`, as any venv that tool wrote.

**The measurements store** (`store.root`, a checkout of the data repository, fsla-results, which `init` names: the
sibling `fsla-results`; read, and checked, by the commands that store -- a row's store step -- never by `check`, which reads only
what every developer needs) is data, which nothing imports; its code is fsla-devtools' (`fsla_devtools.results`), which `init` links
into each checkout's own venv by a one-line `fsla_devtools.pth` naming the checkout's own pin's devtools, and `dev-env` links each
venv it writes. The store's own command line is `bazel run //:checks.results` (`commit -m` commits the records).

**Running a CPU-heavy command as an action runs** is `python -m fsla_devtools.locks.host [--exclusive] -- <cmd>`:
under the quiet lock shared (never beside a quiet measurement), niced per `agent.nice`, inside the build's slice under
`machine.build_limit` "machine", as every action's worker holds the quiet lock.

**`bazel --slice`** (the front door's command, fsla-devtools' `build_limit`): under `machine.build_limit` "machine", the build's
slice `fsla-build.slice` written from the machine's budget, the user's systemd manager reloaded and the slice started;
`check` holds it ([`setup.md`](../setup.md#the-build-limit)).
