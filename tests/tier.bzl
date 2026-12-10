"""A TEST FILE AS ONE TARGET (docs/guides/testing.md#running-it): `bazel/defs.bzl`'s `pytest_tier` over one file, depending on what the file reads
and nothing else, so an edit reruns the files that read it. A CPU test is the file's rows that launch nothing, run with no device visible; a device
test is its rows marked `cuda`, on the first platform that serves the build's architecture. Each carries its tier's tag (`TIERS`, fsla-devtools'
docs/guides/gate.md#the-tags), a device test `gpu` beside it, so a run selects a tier by its tag: `bazel test //... --test_tag_filters=oracle`."""

load("//bazel:defs.bzl", "pytest_tier")
load("//bazel:flags.bzl", "BUILT_ARCHS")

#: THE TEST TIERS, each a tag its tests carry (docs/rules/testing/tiers.md): a kernel's `first_run` names one (tools/lint/coverage.py)
TIERS = ["unit", "integration", "oracle"]

#: WHAT A DEVICE TEST NEEDS of its execution platform (fsla-devtools' README.md#gpu-routing): the build's architecture (`BUILT_ARCHS`)
DEVICE_NEEDS = ["sm_%s" % arch for arch in BUILT_ARCHS]

#: fsla-devtools' shared pins (the toolkit pin tests/unit/test_cuda_toolkit_pin.py reads, the action environment's image tests/unit/test_devbox_base.py
#: holds `devbox_base` to), and the pinned toolchain's root, whose c++filt tools/kernels.py's `demangle` runs
DEVTOOLS_PINS = {
    "@fsla_devtools//pins:cuda_toolkit_pin.json": "FSLA_DEVTOOLS",
    "@fsla_devtools//pins:devbox_base_pin.json": "FSLA_DEVTOOLS",
}
HOST_TOOLCHAIN = {"@host_toolchain//:binaries": "FSLA_HOST_TOOLCHAIN"}

def _given(kwargs):
    """The attributes the caller gave: an inherited one left alone is None."""
    return {key: value for key, value in kwargs.items() if value != None}

def _cpu_test_impl(name, visibility, data, **kwargs):
    pytest_tier(
        name = name,
        visibility = visibility,
        tier = "unit",
        size = "medium",
        tests = ["tests/unit/%s.py" % name],
        marks = "not cuda",
        data = ["//tests/unit:%s.py" % name] + data,
        **_given(kwargs)
    )

cpu_test = macro(
    doc = """The CPU rows of `tests/unit/<name>.py`: the file and `data`, which is what it reads (its trace). Tagged `unit`.""",
    implementation = _cpu_test_impl,
    inherit_attrs = pytest_tier,
    attrs = {
        "data": attr.label_list(mandatory = True, allow_files = True, configurable = False, doc = "what the file reads"),
        "tier": None,
        "size": None,
        "tests": None,
        "marks": None,
        "needs": None,
    },
)

def _device_test_impl(name, visibility, file, data, **kwargs):
    pytest_tier(
        name = name,
        visibility = visibility,
        tier = "unit",
        size = "large",
        tests = ["tests/unit/%s.py" % file],
        marks = "cuda",
        needs = DEVICE_NEEDS,
        data = ["//tests/unit:%s.py" % file] + data,
        **_given(kwargs)
    )

device_test = macro(
    doc = """The rows of `tests/unit/<file>.py` marked `cuda`, on a device: the file and `data`. `timeout` is the kill timeout, about
    three times its file's measured run on an H100 (a file's default: 11 s, 2026-11-30, with the solve's check on the producer's floor
    cell: its host model ~25 s on this box's CPU, unmeasured on the H100's host) or more.""",
    implementation = _device_test_impl,
    inherit_attrs = pytest_tier,
    attrs = {
        "file": attr.string(mandatory = True, configurable = False, doc = "the test file's name under tests/unit"),
        "data": attr.label_list(mandatory = True, allow_files = True, configurable = False, doc = "what the file reads"),
        "timeout": attr.string(default = "moderate", configurable = False, doc = "the kill timeout"),
        "tier": None,
        "size": None,
        "tests": None,
        "marks": None,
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
