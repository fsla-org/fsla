"""FSLA-DEVTOOLS' RULES BOUND TO THIS WORKSPACE (docs/guides/build-graph.md#rules): each handed the environment
(`@fsla_env`), the tracked tree (`@fsla_tree`) and the workspace's own labels."""

load("//bazel:arms.bzl", "KERNELS")
load(
    "@fsla_devtools//bazel:defs.bzl",
    _arm = "arm",
    _checkout_test = "checkout_test",
    _committed_file = "committed_file",
    _comparison = "comparison",
    _device_lane = "device_lane",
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
    _tree_test = "tree_test",
    _workspace_stamp = "workspace_stamp",
)
load("@fsla_env//:flags.bzl", "VENV")

#: THE GENERIC RULES are fsla-devtools' (`@fsla_devtools//bazel:defs.bzl`), each a symbolic macro here too: it takes its devtools
#: macro's attributes and hands it this workspace's environment (VENV), its interpreter and the pinned toolkit; a device step is
#: keyed on its execution platform, never on a devices' identity input. Every test states its `size`, and its tier where
#: its tags do not carry one (`TIERS`).

#: THE TIER TAGS (fsla-devtools' docs/guides/gate.md#the-tags): what a test is, which a run selects by
TIERS = ["unit", "integration", "oracle", "lint"]

_SIZE = attr.string(mandatory = True, values = ["small", "medium", "large", "enormous"], configurable = False, doc = "the test's size")
_TIER = attr.string(mandatory = True, values = TIERS, configurable = False, doc = "the test's tier tag")
_PYTHON = Label("@fsla_env//:python")

def _given(kwargs):
    """The attributes the caller gave: an inherited one left alone is None."""
    return {key: value for key, value in kwargs.items() if value != None}

def _tagged(*lists):
    """The tags of `lists`, each once, in order."""
    out = []
    for tags in lists:
        for tag in tags or []:
            if tag not in out:
                out.append(tag)
    return out

def _tree_test_impl(name, visibility, tier, tags, **kwargs):
    _tree_test(name = name, visibility = visibility, venv = VENV, tags = _tagged([tier], tags), **_given(kwargs))

tree_test = macro(
    doc = """A check over the tree's tracked files, the environment's tools on PATH: one test, cached on what it reads.""",
    implementation = _tree_test_impl,
    inherit_attrs = _tree_test,
    attrs = {"tier": _TIER, "size": _SIZE, "venv": None},
)

def _lint_test_impl(name, visibility, commit, tags, **kwargs):
    _tree_test(name = name, visibility = visibility, venv = VENV, tags = _tagged(["lint"], ["commit"] if commit else [], tags),
               **_given(kwargs))

lint_test = macro(
    doc = """A lint over the tree's tracked files (`tree_test`), tagged `lint`; `commit` for one cheap and important enough for
    every commit (fsla-devtools' docs/guides/gate.md#the-tags: the commit hook runs it).""",
    implementation = _lint_test_impl,
    inherit_attrs = _tree_test,
    attrs = {
        "commit": attr.bool(configurable = False, doc = "the commit hook runs it"),
        "size": _SIZE,
        "venv": None,
    },
)

def _tool_test_impl(name, visibility, **kwargs):
    _tool_test(name = name, visibility = visibility, python = _PYTHON, **_given(kwargs))

tool_test = macro(
    doc = """A check that is one run of a tree tool over files the graph names, on the environment's base interpreter.""",
    implementation = _tool_test_impl,
    inherit_attrs = _tool_test,
    attrs = {"size": _SIZE, "python": None},
)

def _committed_file_impl(name, visibility, **kwargs):
    _committed_file(name = name, visibility = visibility, python = _PYTHON, **_given(kwargs))

committed_file = macro(
    doc = """A committed file the graph writes (fsla-devtools' `committed_file`, docs/guides/build-graph.md#committed-files), its
    check on the environment's base interpreter.""",
    implementation = _committed_file_impl,
    inherit_attrs = _committed_file,
    attrs = {"python": None},
)

def _lock_update_impl(name, visibility, **kwargs):
    _lock_update(name = name, visibility = visibility, uv = Label("@uv//:uv"), python_version = "3.11",
                 extra_index_urls = ["https://download.pytorch.org/whl/cu130"], **_given(kwargs))

lock_update = macro(
    doc = """The environment's lock update (fsla-devtools' `lock_update`, docs/guides/build-graph.md#environment): `requirements.lock`
    from `requirements.in` by the pinned uv for CPython 3.11, the torch wheels' index beside the default.""",
    implementation = _lock_update_impl,
    inherit_attrs = _lock_update,
    attrs = {"uv": None, "python_version": None, "extra_index_urls": None},
)

def _ratchet_test_impl(name, visibility, commit, tags, **kwargs):
    _ratchet_test(name = name, visibility = visibility, venv = VENV, tags = _tagged(["lint"], ["commit"] if commit else [], tags),
                  **_given(kwargs))

ratchet_test = macro(
    doc = """A lint held to its baseline (fsla-devtools' `ratchet_test`, docs/rules/linting/ratchets.md), on the environment, tagged
    `lint` (and `commit` as `lint_test`).""",
    implementation = _ratchet_test_impl,
    inherit_attrs = _ratchet_test,
    attrs = {
        "commit": attr.bool(configurable = False, doc = "the commit hook runs it"),
        "size": _SIZE,
        "venv": None,
    },
)

def _graph_only_test_impl(name, visibility, tags, **kwargs):
    _graph_only_test(name = name, visibility = visibility, venv = VENV, tags = _tagged(["lint"], tags), **_given(kwargs))

graph_only_test = macro(
    doc = """The graph-only gate (fsla-devtools' `graph_only_test`, docs/rules/build/graph-only.md), on the environment, a lint.""",
    implementation = _graph_only_test_impl,
    inherit_attrs = _graph_only_test,
    attrs = {"size": _SIZE, "venv": None},
)

def _py_targets_test_impl(name, visibility, tags, **kwargs):
    _py_targets_test(name = name, visibility = visibility, venv = VENV, tags = _tagged(["lint"], tags), **_given(kwargs))

py_targets_test = macro(
    doc = """The Python's targets held to its imports (fsla-devtools' `py_targets_test`), on the environment.""",
    implementation = _py_targets_test_impl,
    inherit_attrs = _py_targets_test,
    attrs = {"size": _SIZE, "venv": None},
)

def _host_toolchain_test_impl(name, visibility, **kwargs):
    _host_toolchain_test(name = name, visibility = visibility, python = _PYTHON, **_given(kwargs))

host_toolchain_test = macro(
    doc = """The host toolchain held to its pin (fsla-devtools' `host_toolchain_test`), its probe on the environment's interpreter.""",
    implementation = _host_toolchain_test_impl,
    inherit_attrs = _host_toolchain_test,
    attrs = {"size": _SIZE, "python": None},
)

def _checkout_test_impl(name, visibility, **kwargs):
    _checkout_test(name = name, visibility = visibility, venv = VENV, anchor = Label("//:MODULE.bazel"), **_given(kwargs))

checkout_test = macro(
    doc = """A check of the commit, run in the checkout, outside the sandbox, never cached.""",
    implementation = _checkout_test_impl,
    inherit_attrs = _checkout_test,
    attrs = {"size": _SIZE, "venv": None, "anchor": None},
)

def _tool_run_impl(name, visibility, **kwargs):
    _tool_run(name = name, visibility = visibility, venv = VENV, **_given(kwargs))

tool_run = macro(
    doc = """A tree tool run by `bazel run` in the checkout, on the environment's interpreter (docs/guides/build-graph.md#use): its
    arguments follow `--`.""",
    implementation = _tool_run_impl,
    inherit_attrs = _tool_run,
    attrs = {"venv": None},
)

#: THIS TREE'S BUNDLE LAYOUT (docs/guides/measurement.md#entries): the arm tables laid out where `measure/provider.py` reads a
#: tree's (`build/generated`); `fsla` and the extension must load from inside the bundle
_ARM_TABLES = {Label("//csrc/fsla:%s_table" % family): "build/generated/%s_arms.py" % family for family in KERNELS}

def _timing_bundle_impl(name, visibility, **kwargs):
    _timing_bundle(name = name, visibility = visibility, layout = _ARM_TABLES, venv = VENV, python = _PYTHON, **_given(kwargs))

timing_bundle = macro(
    doc = """A bundle of this tree (docs/guides/measurement.md#entries): the Python its executors import and the library with its
    build record, the arm tables laid out where `measure/provider.py` reads them, on the composed environment.""",
    implementation = _timing_bundle_impl,
    inherit_attrs = _timing_bundle,
    attrs = {"layout": None, "venv": None, "python": None},
)

def _timing_entry_impl(name, visibility, **kwargs):
    _timing_entry(name = name, visibility = visibility, bundle = Label("//measure:bundle"), **_given(kwargs))

timing_entry = macro(
    doc = """A timing entry of this tree: an executor of `measure/provider.py` on cells (`@fsla_cells//:<cell>`), or the clock
    reader (`kind = "clock"`), in this tree's bundle (`//measure:bundle`).""",
    implementation = _timing_entry_impl,
    inherit_attrs = _timing_entry,
    attrs = {"bundle": None},
)

def _diff_side_impl(name, visibility, **kwargs):
    _diff_side(name = name, visibility = visibility, bundle = Label("//measure:side_bundle"), **_given(kwargs))

diff_side = macro(
    doc = """A diff side of this tree (docs/guides/measurement.md#the-diffs): an executor of `tests/oracle/sides.py` on cells, in the
    sides' bundle (`//measure:side_bundle`).""",
    implementation = _diff_side_impl,
    inherit_attrs = _diff_side,
    attrs = {"bundle": None},
)

def _device_session_impl(name, visibility, **kwargs):
    _device_session(name = name, visibility = visibility, workspace = native.module_name(), venv = VENV, **_given(kwargs))

device_session = macro(
    doc = """An interleaved session over timing entries or a memory pass, a device action routed by its needs and stored by its
    store step at its own label (`bazel build`: docs/guides/measurement.md#sessions).""",
    implementation = _device_session_impl,
    inherit_attrs = _device_session,
    attrs = {"workspace": None, "venv": None},
)

#: a device step's JIT (Triton's driver, compiled when a kernel first runs) compiles against the pinned interpreter's
#: headers, a device tier's and a device instrument's alike
_DEVICE = {"python_headers": Label("//bazel:python_headers")}

def _instrument_impl(name, visibility, needs, **kwargs):
    _instrument(name = name, visibility = visibility, venv = VENV, needs = needs, **((_DEVICE if needs else {}) | _given(kwargs)))

instrument = macro(
    doc = """An instrument (docs/guides/measurement.md#instruments): a tool's JSON over the files it reads, on the environment's
    interpreter, a build output; one on the device declares its `needs` (and `timeout_s`) and is a device action, routed by them as
    a device tier is and keyed on the platform it ran on (fsla-devtools' README.md#instruments), its JIT handed the graph's compiler
    and the pinned interpreter's headers as a device tier's is (`_DEVICE`).""",
    implementation = _instrument_impl,
    inherit_attrs = _instrument,
    attrs = {"venv": None, "python_headers": None},
)

def _results_store_impl(name, visibility, **kwargs):
    _results_store(name = name, visibility = visibility, workspace = native.module_name(), venv = VENV, python = _PYTHON,
                   **_given(kwargs))

results_store = macro(
    doc = """A build output's record (docs/guides/measurement.md#instruments): `bazel build` stores each of its files at this target's
    label through the store step (fsla-devtools' README.md#the-store-step), unless the store already holds it; `manual`, and
    compatible only on a machine whose sandbox mounts a store.""",
    implementation = _results_store_impl,
    inherit_attrs = _results_store,
    attrs = {"workspace": None, "venv": None, "python": None},
)

def _workspace_stamp_impl(name, visibility):
    _workspace_stamp(name = name, visibility = visibility, python = _PYTHON)

workspace_stamp = macro(
    doc = """The workspace's stamp as `<name>.stamp.json`: the commit a program run by `bazel run` stores what it measured against.""",
    implementation = _workspace_stamp_impl,
)

#: THE TEST TIERS (docs/guides/testing.md#running-it): each tier one target, as pytest runs it, on the environment with the
#: pinned toolkit the tests compile with (an input, so a new one reruns them); a tier's dev config is an input, never a path
#: of the checkout: a CPU tier's the machine's (the locks' keys), a device tier's its platform's backend's
#: (fsla-devtools' README.md#the-local-sandbox)
_TIER_TOOLKIT = {
    "nvcc": Label("@cuda_tools//:bin/nvcc"),
    "toolkit": Label("@cuda_tools//:toolkit"),
}

def _pytest_tier_impl(name, visibility, tier, tags, **kwargs):
    given = _given(kwargs)
    _pytest_tier(name = name, visibility = visibility, venv = VENV, tags = _tagged([tier], tags),
                 **(_TIER_TOOLKIT | (_DEVICE if given.get("needs") else {}) | given))

pytest_tier = macro(
    doc = """A test tier as one target, which takes no lock: its worker's entrypoint holds every lock its needs name (fsla-devtools'
    README.md#the-one-worker). A device tier declares what it needs of its execution platform (`needs`, fsla-devtools'
    README.md#gpu-routing), which routes it to the first of the machine's platforms that has it and keys its pass on that
    platform; it takes the server's GPU (`resources:gpu:1`), and a machine none of whose platforms has it skips it.""",
    implementation = _pytest_tier_impl,
    inherit_attrs = _pytest_tier,
    attrs = {"tier": _TIER, "size": _SIZE, "venv": None},
)

#: one arm of a pair's comparison: its registry cell, its parameters and its form (fsla-devtools' `arm`)
arm = _arm

def _comparison_impl(name, visibility, tier, tags, **kwargs):
    given = _given(kwargs)
    _comparison(name = name, visibility = visibility, venv = VENV, tags = _tagged([tier], tags),
                **(_TIER_TOOLKIT | (_DEVICE if given.get("needs") else {}) | given))

comparison = macro(
    doc = """A pair's arms under the tolerance rules (fsla-devtools' `comparison`, docs/specs/measurement/comparison.md of
    fsla-devtools): each arm a test tier as `pytest_tier` makes one, on this workspace's environment with the pinned toolkit, a
    device arm routed by its `needs`.""",
    implementation = _comparison_impl,
    inherit_attrs = _comparison,
    attrs = {"tier": _TIER, "size": _SIZE, "venv": None},
)

def _device_sanitize_impl(name, visibility, tests, exceptions, tool_names, tool_options, size, tags, **kwargs):
    pin = Label("@fsla_devtools//pins:cuda_toolkit_pin.json")
    cmd = ["python3", "-m", "fsla_devtools.sanitize", "--sanitizer", "{compute-sanitizer}", "--pin", "{%s}" % pin.name]
    for test in tests:
        cmd += ["--test", test]
    for tool in tool_names or []:
        cmd += ["--tool", tool]
    if exceptions:
        cmd += ["--exceptions", exceptions]
    if tool_options:
        cmd += ["--tool-options", json.encode(tool_options)]
    given = _given(kwargs)
    _device_lane(
        name = name,
        visibility = visibility,
        venv = VENV,
        cmd = cmd,
        timeout = "eternal",
        size = size or "enormous",
        tools = {Label("@cuda_tools//:compute_sanitizer"): "compute-sanitizer", pin: pin.name},
        tags = _tagged(["unit"], tags),
        **(_TIER_TOOLKIT | _DEVICE | given)
    )

device_sanitize = macro(
    doc = """A kernel's sanitizer lane: the pinned toolkit's own compute-sanitizer over each of `tests` (pytest node ids, each a test
    of the kernel) under each tool, by `fsla_devtools.sanitize`, which reads the whole report and holds the binary to the toolkit
    pin's version text; `exceptions` the kernel's declared exceptions as JSON text. A device lane (`manual`, tagged `lane`), run by a
    person when the kernel's stage completes: never part of a suite a commit runs.""",
    implementation = _device_sanitize_impl,
    inherit_attrs = _device_lane,
    attrs = {
        "tests": attr.string_list(mandatory = True, configurable = False, doc = "pytest node ids, each a test of the kernel"),
        "exceptions": attr.string(configurable = False, doc = "the kernel's declared exceptions, as JSON text"),
        "tool_names": attr.string_list(configurable = False, doc = "the tools to run; none: memcheck, synccheck and initcheck"),
        "tool_options": attr.string_list_dict(configurable = False, doc = "for a tool, the options passed to compute-sanitizer for that tool's run alone, as given"),
        "size": attr.string(default = "enormous", values = ["small", "medium", "large", "enormous"], configurable = False),
        "timeout": None,
        "cmd": None,
        "tools": None,
        "venv": None,
    },
)

def _package_hermetic_test_impl(name, visibility, **kwargs):
    _package_hermetic_test(name = name, visibility = visibility, venv = VENV, allowlist = Label("//tools:hermetic.json"), cc = True,
                           sandbox = True, **_given(kwargs))

package_hermetic_test = macro(
    doc = """The hermetic check of a package's tests (fsla-devtools' `package_hermetic_test`), the last call of its BUILD file: every
    test the package made, read against this tree's allowlist.""",
    implementation = _package_hermetic_test_impl,
    inherit_attrs = _package_hermetic_test,
    finalizer = True,
    attrs = {"venv": None, "allowlist": None, "cc": None, "sandbox": None},
)

def _repo_checks_impl(name, visibility, **kwargs):
    _repo_checks(
        name = name,
        visibility = visibility,
        venv = VENV,
        docrefs_python = Label("@fsla_env//:python"),
        docrefs_tool = Label("@docrefs//:docrefs.py"),
        docrefs_anchor = Label("//:MODULE.bazel"),
        hermetic_cc = True,
        **_given(kwargs)
    )

repo_checks = macro(
    doc = """The standard checks (fsla-devtools' `repo_checks`, docs/guides/build-graph.md#checks) on the environment, its doc
    references on the environment's interpreter and the pinned docrefs tool; the tree compiles C++, so the hermetic check's one
    toolchain is the pinned one.""",
    implementation = _repo_checks_impl,
    inherit_attrs = _repo_checks,
    attrs = {"venv": None, "docrefs_python": None, "docrefs_tool": None, "docrefs_anchor": None, "hermetic_cc": None},
)
