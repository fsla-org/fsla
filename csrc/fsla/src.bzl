"""THE SOURCE DIRECTORIES' MACROS (docs/guides/build-graph.md#compile): each directory of `src/` has its own BUILD file holding its files as
targets (`:sources` every file, `:headers` its headers), its hand units (`cuda_src_units`) and its headers' self-check units
(`header_selfcheck`: one unit a header, containing the header twice, tools/header_selfcheck.py)."""

load("//bazel:cuda.bzl", "cuda_unit")
load("//bazel/private:selfcheck.bzl", "header_selfcheck_sources")
load("//bazel:flags.bzl", "BUILT_ARCHS", "NVCC_FLAGS")

#: the directories of `src/`, each its own package
SRC_DIRS = ["carry", "carry/blackwell", "carry_backward_plan", "carry_backward_plan/blackwell", "carry_backward_read", "carry_backward_read/blackwell", "carry_backward_write", "carry_backward_write/blackwell", "carry_plan", "carry_plan/blackwell", "common", "common/atoms", "common/carry", "common/plan", "common/produce", "common/resource", "decode", "decode/blackwell", "intra", "intra/blackwell", "intra_backward", "intra_backward/blackwell", "produce_decode", "produce_decode/blackwell", "produce_prefill", "produce_prefill/blackwell", "produce_prefill_backward", "produce_prefill_backward/blackwell", "readout", "readout/blackwell", "readout_backward", "readout_backward/blackwell"]

#: the directories of `src/` that hold headers, each with its headers' self-check units: a family whose kernel is not built holds its
#: `arms.bzl` alone
HEADER_DIRS = ["carry", "carry/blackwell", "carry_backward_plan", "carry_backward_plan/blackwell", "carry_backward_read", "carry_backward_read/blackwell", "carry_backward_write", "carry_backward_write/blackwell", "carry_plan", "carry_plan/blackwell", "common", "common/atoms", "common/carry", "common/plan", "common/produce", "common/resource", "decode", "decode/blackwell", "intra", "intra/blackwell", "intra_backward", "intra_backward/blackwell", "produce_decode", "produce_decode/blackwell", "produce_prefill", "produce_prefill/blackwell", "produce_prefill_backward", "produce_prefill_backward/blackwell", "readout", "readout/blackwell", "readout_backward", "readout_backward/blackwell"]

#: All CUDA units use the FSLA, planner, generated, Python and PyTorch headers.
UNIT_DEPS = [
    "//csrc/fsla:headers",
    "//csrc/fsla:plan_headers",
    "//csrc/fsla:generated",
    "//bazel:python_headers",
    "//bazel:torch_headers",
]

def _cuda_src_units_impl(name, visibility, srcs, extra_deps):
    cuda_unit(
        name = name,
        visibility = visibility or ["//:__subpackages__"],
        srcs = srcs,
        copts = NVCC_FLAGS,
        deps = UNIT_DEPS + extra_deps,
    )

cuda_src_units = macro(
    doc = """The directory's hand units, one action a source (`bazel/cuda.bzl`'s `cuda_unit`); what their kernels keep is declared
    beside them in the directory's `kernel_checks`.""",
    implementation = _cuda_src_units_impl,
    attrs = {
        "srcs": attr.label_list(mandatory = True, allow_files = True, configurable = False, doc = "the directory's sources"),
        "extra_deps": attr.label_list(configurable = False, doc = "dependencies beside `UNIT_DEPS`"),
    },
)

def _header_selfcheck_impl(name, visibility, headers, directory):
    visibility = visibility or ["//:__subpackages__"]
    header_selfcheck_sources(name = name + "_sources", visibility = visibility, headers = headers, directory = directory)
    cuda_unit(
        name = name + "_units",
        visibility = visibility,
        srcs = [":" + name + "_sources"],
        archs = ["compute_%s:sm_%s" % (arch, arch) for arch in BUILT_ARCHS],
        copts = NVCC_FLAGS,
        deps = UNIT_DEPS + ["//bazel:cuda_headers"],
    )

header_selfcheck = macro(
    doc = """One self-check unit a header of the directory (`src/<directory>/<header>.cuh` is `<directory>__<header>_selfcheck`), compiled for each
    built architecture: the headers that reach torch need the toolkit's libraries' headers the registration unit gets. Named
    `header_selfcheck`: `header_selfcheck_sources` the sources, `header_selfcheck_units` the units.""",
    implementation = _header_selfcheck_impl,
    attrs = {
        "headers": attr.string_list(mandatory = True, configurable = False, doc = "the directory's headers' file names (a glob of `*.cuh`)"),
        "directory": attr.string(mandatory = True, configurable = False, doc = "the directory under `csrc/fsla/src` (`common/atoms`)"),
    },
)
