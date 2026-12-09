"""FSLA-DEVTOOLS' RULES BOUND TO THIS WORKSPACE (docs/guides/build-graph.md#rules): each handed the environment
(`@fsla_env`), the tracked tree (`@fsla_tree`) and the workspace's own labels."""

load("//bazel:arms.bzl", "ARM_FAMILIES")
load(
    "@fsla_devtools//bazel:defs.bzl",
    _arm = "arm",
    _checkout_test = "checkout_test",
    _committed_file = "committed_file",
    _comparison = "comparison",
    _device_sanitize = "device_sanitize",
    _device_session = "device_session",
    _diff_side = "diff_side",
    _graph_only_test = "graph_only_test",
    _host_toolchain_test = "host_toolchain_test",
    _instrument = "instrument",
    _lock_update = "lock_update",
    _package_hermetic_test = "package_hermetic_test",
    _pytest_tier = "pytest_tier",
    _py_targets_test = "py_targets_test",
    _ratchet_test = "ratchet_test",
    _repo_checks = "repo_checks",
    _results_store = "results_store",
    _timing_bundle = "timing_bundle",
    _timing_entry = "timing_entry",
    _tool_run = "tool_run",
    _tool_test = "tool_test",
    _tree_part = "tree_part",
    _tree_test = "tree_test",
    _workspace_stamp = "workspace_stamp",
)
load("@fsla_env//:flags.bzl", "VENV")
load("@fsla_tree//:tree.bzl", "TRACKED")

#: THE GENERIC RULES are fsla-devtools' (`@fsla_devtools//bazel:defs.bzl`), each handed this workspace's environment:
#: its environment by label (VENV), its interpreter, the tracked tree (TRACKED) and the pinned toolkit; a device step is keyed
#: on its execution platform, never on a devices' identity input

def tree_test(**kwargs):
    """A check over the tree's tracked files, the environment's tools on PATH: one test, cached on what it reads."""
    _tree_test(venv = VENV, **kwargs)

#: A LINT SAYS SO BY ITS TAGS (fsla-devtools' docs/guides/gate.md#the-tags): `lint`, and `commit` for one the commit hook runs
def _lint_tags(tags, commit):
    return tags + ["lint"] + (["commit"] if commit else [])

def lint_test(tags = [], commit = False, **kwargs):
    """A lint over the tree's tracked files (`tree_test`), tagged `lint`; `commit` for one cheap and important enough for
    every commit (the commit hook runs it)."""
    _tree_test(venv = VENV, tags = _lint_tags(tags, commit), **kwargs)

def tool_test(**kwargs):
    """A check that is one run of a tree tool over files the graph names, on the environment's base interpreter."""
    _tool_test(python = Label("@fsla_env//:python"), **kwargs)

def committed_file(**kwargs):
    """A committed file the graph writes (fsla-devtools' `committed_file`, docs/guides/build-graph.md#committed-files), its check
    on the environment's base interpreter."""
    _committed_file(python = Label("@fsla_env//:python"), **kwargs)

def lock_update(**kwargs):
    """The environment's lock update (fsla-devtools' `lock_update`, docs/guides/build-graph.md#environment): `requirements.lock`
    from `requirements.in` by the pinned uv for CPython 3.11, the torch wheels' index beside the default."""
    _lock_update(uv = Label("@uv//:uv"), python_version = "3.11",
                 extra_index_urls = ["https://download.pytorch.org/whl/cu130"], **kwargs)

def ratchet_test(tags = [], commit = False, **kwargs):
    """A lint held to its baseline (fsla-devtools' `ratchet_test`, docs/rules/linting/ratchets.md), on the environment, tagged
    `lint` (and `commit` as `lint_test`)."""
    _ratchet_test(venv = VENV, tags = _lint_tags(tags, commit), **kwargs)

def graph_only_test(tags = [], **kwargs):
    """The graph-only gate (fsla-devtools' `graph_only_test`, docs/rules/build/graph-only.md), on the environment, a lint."""
    _graph_only_test(venv = VENV, tags = _lint_tags(tags, False), **kwargs)

def py_targets_test(**kwargs):
    """The Python's targets held to its imports (fsla-devtools' `py_targets_test`), on the environment."""
    _py_targets_test(venv = VENV, **kwargs)

def host_toolchain_test(**kwargs):
    """The host toolchain held to its pin (fsla-devtools' `host_toolchain_test`), its probe on the environment's interpreter."""
    _host_toolchain_test(python = Label("@fsla_env//:python"), **kwargs)

def checkout_test(name, cmd, **kwargs):
    """A check of the commit, run in the checkout, outside the sandbox, never cached."""
    _checkout_test(name = name, cmd = cmd, venv = VENV, anchor = Label("//:MODULE.bazel"), **kwargs)

def tool_run(**kwargs):
    """A tree tool run by `bazel run` in the checkout, on the environment's interpreter
    (docs/guides/build-graph.md#use): its arguments follow `--`."""
    _tool_run(venv = VENV, **kwargs)

#: THIS TREE'S BUNDLE LAYOUT (docs/guides/measurement.md#entries): the arm tables laid out where `measure/provider.py` reads a
#: tree's (`build/generated`); `fsla` and the extension must load from inside the bundle
_ARM_TABLES = {Label("//csrc/fsla:%s_table" % family): "build/generated/%s_arms.py" % family for family in ARM_FAMILIES}

def timing_bundle(name, **kwargs):
    """A BUNDLE of this tree (docs/guides/measurement.md#entries): the Python its executors import and the library with its
    build record, the arm tables laid out where `measure/provider.py` reads them, on the composed environment."""
    _timing_bundle(name = name, layout = _ARM_TABLES, venv = VENV, python = Label("@fsla_env//:python"), **kwargs)

def timing_entry(name, **kwargs):
    """A timing entry of this tree: an executor of `measure/provider.py` on cells (`@fsla_cells//:<cell>`), or the clock
    reader (`kind = "clock"`), in this tree's bundle (`//measure:bundle`)."""
    _timing_entry(name = name, bundle = Label("//measure:bundle"), **kwargs)

def diff_side(name, **kwargs):
    """A DIFF SIDE of this tree (docs/guides/measurement.md#the-diffs): an executor of `tests/oracle/sides.py` on cells, in the
    sides' bundle (`//measure:side_bundle`)."""
    _diff_side(name = name, bundle = Label("//measure:side_bundle"), **kwargs)

def device_session(name, **kwargs):
    """An interleaved session over timing entries or a memory pass, a device action routed by its needs
    and stored by its store step at its own label (`bazel build`: docs/guides/measurement.md#sessions)."""
    _device_session(name = name, workspace = native.module_name(), venv = VENV, **kwargs)

#: a device step's JIT (Triton's driver, compiled when a kernel first runs) compiles against the pinned interpreter's
#: headers, a device tier's and a device instrument's alike
_DEVICE = {"python_headers": Label("//bazel:python_headers")}

def instrument(name, needs = [], **kwargs):
    """AN INSTRUMENT (docs/guides/measurement.md#instruments): a tool's JSON over the files it reads, on the environment's
    interpreter, a build output; one on the device declares its `needs` (and `timeout_s`) and is a device action, routed
    by them as a device tier is and keyed on the platform it ran on (fsla-devtools' README.md#instruments), its JIT handed
    the graph's compiler and the pinned interpreter's headers as a device tier's is (`_DEVICE`)."""
    _instrument(name = name, venv = VENV, needs = needs, **((_DEVICE if needs else {}) | kwargs))

def results_store(name, **kwargs):
    """A BUILD OUTPUT'S RECORD (docs/guides/measurement.md#instruments): `bazel build` stores each of its files at this target's
    label through the store step (fsla-devtools' README.md#the-store-step), unless the store already holds it; `manual`,
    and compatible only on a machine whose sandbox mounts a store."""
    _results_store(name = name, workspace = native.module_name(), venv = VENV, python = Label("@fsla_env//:python"), **kwargs)

def workspace_stamp(name):
    """The workspace's stamp as `<name>.stamp.json`: the commit a program run by `bazel run` stores what it measured
    against."""
    _workspace_stamp(name = name, python = Label("@fsla_env//:python"))

def tree_part(parts = {}):
    """This package's part of the tree (`git ls-files`, @fsla_tree): `tracked`, `tracked_python` and each of `parts`."""
    _tree_part(TRACKED, parts)

#: THE TEST TIERS (docs/guides/testing.md#running-it): each tier one target, as pytest runs it, on the environment with the
#: pinned toolkit the tests compile with (an input, so a new one reruns them); a tier's dev config is an input, never a path
#: of the checkout: a CPU tier's the machine's (the locks' keys), a device tier's its platform's backend's
#: (fsla-devtools' README.md#the-local-sandbox)
_TIER_TOOLKIT = {
    "nvcc": Label("@cuda_tools//:bin/nvcc"),
    "toolkit": Label("@cuda_tools//:toolkit"),
}

def pytest_tier(name, needs = [], **kwargs):
    """A test tier as one target, which takes no lock: its worker's entrypoint holds every lock its needs name (fsla-devtools'
    README.md#the-one-worker). A device tier declares what it
    needs of its execution platform (`needs`, fsla-devtools' README.md#gpu-routing), which routes it to the first of the
    machine's platforms that has it and keys its pass on that platform; it takes the server's GPU (`resources:gpu:1`),
    and a machine none of whose platforms has it skips it."""
    _pytest_tier(name = name, venv = VENV, needs = needs, **(_TIER_TOOLKIT | (_DEVICE if needs else {}) | kwargs))

#: one arm of a pair's comparison: its registry cell, its parameters and its form (fsla-devtools' `arm`)
arm = _arm

def comparison(name, needs = [], **kwargs):
    """A PAIR'S ARMS under the tolerance rules (fsla-devtools' `comparison`, docs/specs/measurement/comparison.md of
    fsla-devtools): each arm a test tier as `pytest_tier` makes one, on this workspace's environment with the pinned
    toolkit, a device arm routed by its `needs`."""
    _comparison(name = name, venv = VENV, needs = needs, **(_TIER_TOOLKIT | (_DEVICE if needs else {}) | kwargs))

def device_sanitize(name, **kwargs):
    """A kernel's sanitizer lane (fsla-devtools' `device_sanitize`): the pinned toolkit's own compute-sanitizer, held to the
    toolkit pin's version text."""
    _device_sanitize(
        name = name,
        venv = VENV,
        sanitizer = Label("@cuda_tools//:compute_sanitizer"),
        pin = Label("@fsla_devtools//pins:cuda_toolkit_pin.json"),
        **(_TIER_TOOLKIT | _DEVICE | kwargs)
    )

def package_hermetic_test(**kwargs):
    """THE HERMETIC CHECK OF A PACKAGE'S TESTS (fsla-devtools' `package_hermetic_test`), the last call of its BUILD file: every
    test the package made read as `//:hermetic` reads its targets, against this tree's allowlist."""
    _package_hermetic_test(venv = VENV, allowlist = Label("//tools:hermetic.json"), cc = True, sandbox = True, tags = ["lint"], **kwargs)

def repo_checks(docrefs, hermetic = {}, **kwargs):
    """THE STANDARD CHECKS (fsla-devtools' `repo_checks`, docs/guides/build-graph.md#checks) on the environment, its doc
    references on the environment's interpreter and the pinned docrefs tool; the tree compiles C++, so the hermetic check's one
    toolchain is the pinned one."""
    _repo_checks(venv = VENV, docrefs = {"python": Label("@fsla_env//:python"), "tool": Label("@docrefs//:docrefs.py"),
                                          "anchor": Label("//:MODULE.bazel")} | docrefs,
                  hermetic = {"cc": True} | hermetic, **kwargs)
