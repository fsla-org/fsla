"""A TEST FILE AS ONE TARGET (docs/guides/testing.md#running-it): `bazel/defs.bzl`'s `pytest_tier` over one file, depending on what the file reads
and nothing else, so an edit reruns the files that read it. A CPU test is the file's rows that launch nothing, run with no device visible; a device
test is its rows marked `cuda`, on the first platform that serves the build's architecture. Each carries its tier's tag (`TIERS`, fsla-devtools'
docs/guides/gate.md#the-tags), a device test `gpu` beside it, so a run selects a tier by its tag: `bazel test --gpu_work //... --test_tag_filters=oracle`. A unit test's file is in the package its call is in:
a package's own `tests/` folder (tagged `unit`) or `tests/integration` (tagged `integration`, docs/rules/testing/tiers.md)."""

load("//bazel:defs.bzl", "instrument", "pytest_tier", "results_store")
load("//bazel:flags.bzl", "BUILT_ARCHS")

#: THE TEST TIERS, each a tag its tests carry (docs/rules/testing/tiers.md): a kernel's `first_run` names one (tools/lint/coverage.py)
TIERS = ["unit", "integration", "oracle"]

#: WHAT A DEVICE TEST NEEDS of its execution platform (fsla-devtools' README.md#gpu-routing): the build's architecture (`BUILT_ARCHS`)
DEVICE_NEEDS = ["sm_%s" % arch for arch in BUILT_ARCHS]

#: fsla-devtools' shared pins (the toolkit pin tests/integration/test_cuda_toolkit_pin.py reads, the action environment's image tests/integration/test_devbox_base.py
#: holds `devbox_base` to), and the pinned toolchain's root, whose c++filt tools/kernels.py's `demangle` runs
DEVTOOLS_PINS = {
    "@fsla_devtools//pins:cuda_toolkit_pin.json": "FSLA_DEVTOOLS",
    "@fsla_devtools//pins:devbox_base_pin.json": "FSLA_DEVTOOLS",
}
HOST_TOOLCHAIN = {"@host_toolchain//:binaries": "FSLA_HOST_TOOLCHAIN"}

def _tier_of_package():
    """The tier a file's rows are in: `integration` for the top-level `tests/integration` package, `unit` for a package's own `tests/` folder."""
    return "integration" if native.package_name() == "tests/integration" else "unit"

def _given(kwargs):
    """The attributes the caller gave: an inherited one left alone is None."""
    return {key: value for key, value in kwargs.items() if value != None}

def _home(file):
    """The package the macro is called in, its file's path and label, and the test's environment: a package's own tests (beside
    what they test: docs/rules/testing/tiers.md) load `tests/conftest.py` as a plugin, which a test under `tests/` finds as its
    conftest."""
    package = native.package_name()
    env = {} if package.startswith("tests/") else {"PYTEST_ADDOPTS": "-p tests.conftest"}
    return ["%s/%s.py" % (package, file)], "//%s:%s.py" % (package, file), env

def _cpu_test_impl(name, visibility, data, tier, **kwargs):
    tests, label, env = _home(name)
    pytest_tier(
        name = name,
        visibility = visibility,
        tier = tier or _tier_of_package(),
        size = "medium",
        tests = tests,
        marks = "not cuda",
        test_env = env,
        data = [label] + data,
        **_given(kwargs)
    )

cpu_test = macro(
    doc = """The CPU rows of `<name>.py` of the package the call is in (a package's own `tests/` or `tests/integration/`): the file and `data`, which is what it reads (its trace). Tagged `unit`, or `integration` in `tests/integration/`.""",
    implementation = _cpu_test_impl,
    inherit_attrs = pytest_tier,
    attrs = {
        "data": attr.label_list(mandatory = True, allow_files = True, configurable = False, doc = "what the file reads"),
        "tier": attr.string(default = "", values = ["", "unit", "integration", "oracle"], configurable = False, doc = "the tier tag where the file is not its package's default (a kernel-vs-oracle check beside its kernel is `oracle`)"),
        "size": None,
        "tests": None,
        "marks": None,
        "test_env": None,
        "needs": None,
    },
)

def _device_test_impl(name, visibility, file, data, tier, **kwargs):
    tests, label, env = _home(file)
    pytest_tier(
        name = name,
        visibility = visibility,
        tier = tier or _tier_of_package(),
        size = "large",
        tests = tests,
        marks = "cuda",
        test_env = env,
        needs = DEVICE_NEEDS,
        data = [label] + data,
        **_given(kwargs)
    )

device_test = macro(
    doc = """The rows of `<file>.py` of the package the call is in marked `cuda`, on a device: the file and `data`. `timeout` is the kill timeout, about
    three times its file's measured run on an H100 (a file's default: 11 s, 2026-11-30, with the solve's check on the producer's floor
    cell: its host model ~25 s on this box's CPU, unmeasured on the H100's host) or more.""",
    implementation = _device_test_impl,
    inherit_attrs = pytest_tier,
    attrs = {
        "file": attr.string(mandatory = True, configurable = False, doc = "the test file's name, in the package the call is in"),
        "data": attr.label_list(mandatory = True, allow_files = True, configurable = False, doc = "what the file reads"),
        "timeout": attr.string(default = "moderate", configurable = False, doc = "the kill timeout"),
        "tier": attr.string(default = "", values = ["", "unit", "integration", "oracle"], configurable = False, doc = "the tier tag where the file is not its package's default (a kernel-vs-oracle check beside its kernel is `oracle`)"),
        "size": None,
        "tests": None,
        "marks": None,
        "test_env": None,
        "needs": None,
    },
)

def _dir_device_test_impl(name, visibility, dir, data, **kwargs):
    pytest_tier(
        name = name,
        visibility = visibility,
        tier = dir,
        size = "large",
        tests = ["tests/%s/%s.py" % (dir, name)],
        needs = DEVICE_NEEDS,
        data = [
            "//tests/%s:%s.py" % (dir, name),
            "//:library",
            #: the registry reads the device parts' architecture facts from warpline's (`hardware/registry.py`'s `warpline_facts_dir`)
            "@warpline//:facts_files",
        ] + data,
        **_given(kwargs)
    )

dir_device_test = macro(
    doc = """A device test file of `tests/<dir>/` (the oracle tier, the integration tier): the file, the built library and `data`, what
    the file imports and reads (its trace on a device). Tagged with its tier, the directory's name.""",
    implementation = _dir_device_test_impl,
    inherit_attrs = pytest_tier,
    attrs = {
        "dir": attr.string(mandatory = True, values = ["integration", "oracle"], configurable = False, doc = "the tier's directory under tests/"),
        "data": attr.label_list(mandatory = True, allow_files = True, configurable = False, doc = "what the file reads"),
        "timeout": attr.string(default = "moderate", configurable = False, doc = "the kill timeout"),
        "tier": None,
        "size": None,
        "tests": None,
        "marks": None,
        "needs": None,
    },
)

def numerical_evidence(name, suite, data):
    """The device tier's raw observations, pinned to the measured bundle."""
    instrument(
        name = name,
        tool = "//tests/oracle:evidence.py",
        arguments = [suite],
        data = data + ["//measure:bundle"],
        needs = DEVICE_NEEDS,
        timeout_s = 360,
        tags = ["manual"],
    )
    results_store(
        name = "store_" + name,
        src = ":" + name,
    )
