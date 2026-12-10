"""THE GRAPH'S RULES, re-exported: the one file a BUILD file or a macro loads them from; it defines nothing
(fsla-devtools' layout lint). Each family is a file of bazel/private/: the generated headers and include roots
(`headers.bzl`), the library with its static manifest and captured verdicts (`extension.bzl`, docs/guides/build-graph.md#compile), a
kernel's compiled-code check and a library verdict's test (`checks.bzl`, docs/guides/build-graph.md#gates), the wheels
(`wheels.bzl`), the unit lints and the compile database (`lints.bzl`, docs/guides/build-graph.md#checks), the full contract
and the library's variants (`contract.bzl`) and fsla-devtools' rules bound to this workspace (`wrappers.bzl`: the checks, the tiers and the comparisons, the timing
entries and sessions, the instruments and the records' stores, docs/guides/measurement.md). The CUDA rule (`cuda.bzl`), the arm
families (`arms.bzl`), the floor (`floor.bzl`), a kernel's measurements (`measurements.bzl`), its checks (`checks.bzl`) and its oracle (`oracle.bzl`) are their own
files beside this one."""

load("//bazel/private:contract.bzl", _full_contract_test = "full_contract_test", _measurement_switch_test = "measurement_switch_test", _distributed_library = "distributed_library", _variant_library = "variant_library", _VARIANT_SWITCHES = "VARIANT_SWITCHES", _with_contract = "with_contract")
load("//bazel/private:checks.bzl", _kernel_check = "kernel_check", _library_verdict_test = "library_verdict_test")
load("//bazel/private:extension.bzl", _fsla_extension = "fsla_extension")
load(
    "//bazel/private:headers.bzl",
    _cuda_root = "cuda_root",
    _fsla_headers = "fsla_headers",
    _include_root = "include_root",
)
load(
    "//bazel/private:lints.bzl",
    _UnitLintInfo = "UnitLintInfo",
    _compile_database = "compile_database",
    _unit_lint_test = "unit_lint_test",
    _unit_lints = "unit_lints",
)
load("@fsla_devtools//bazel:defs.bzl", _tree_part = "tree_part")
load("//bazel/private:stamp.bzl", _csrc_stamp = "csrc_stamp")
load("//bazel/private:runfiles_files.bzl", _runfiles_files = "runfiles_files")
load("//bazel/private:tool_output.bzl", _tool_output = "tool_output")
load("//bazel/private:wheel_files.bzl", _wheel_files = "wheel_files")
load("//bazel/private:wheels.bzl", _fsla_wheels = "fsla_wheels")
load(
    "//bazel/private:wrappers.bzl",
    _arm = "arm",
    _checkout_test = "checkout_test",
    _committed_file = "committed_file",
    _comparison = "comparison",
    _device_sanitize = "device_sanitize",
    _diff_side = "diff_side",
    _graph_only_test = "graph_only_test",
    _host_toolchain_test = "host_toolchain_test",
    _instrument = "instrument",
    _lint_test = "lint_test",
    _lock_update = "lock_update",
    _package_hermetic_test = "package_hermetic_test",
    _device_session = "device_session",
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

cuda_root = _cuda_root
fsla_headers = _fsla_headers
include_root = _include_root

fsla_extension = _fsla_extension

kernel_check = _kernel_check
library_verdict_test = _library_verdict_test

fsla_wheels = _fsla_wheels
wheel_files = _wheel_files
runfiles_files = _runfiles_files
csrc_stamp = _csrc_stamp
tool_output = _tool_output

UnitLintInfo = _UnitLintInfo
compile_database = _compile_database
unit_lint_test = _unit_lint_test
unit_lints = _unit_lints

full_contract_test = _full_contract_test
measurement_switch_test = _measurement_switch_test
with_contract = _with_contract
distributed_library = _distributed_library
variant_library = _variant_library
VARIANT_SWITCHES = _VARIANT_SWITCHES

arm = _arm
checkout_test = _checkout_test
comparison = _comparison
device_sanitize = _device_sanitize
diff_side = _diff_side
graph_only_test = _graph_only_test
host_toolchain_test = _host_toolchain_test
lock_update = _lock_update
lint_test = _lint_test
package_hermetic_test = _package_hermetic_test
ratchet_test = _ratchet_test
repo_checks = _repo_checks
py_targets_test = _py_targets_test
committed_file = _committed_file
instrument = _instrument
device_session = _device_session
pytest_tier = _pytest_tier
results_store = _results_store
timing_bundle = _timing_bundle
timing_entry = _timing_entry
tool_run = _tool_run
tool_test = _tool_test
tree_test = _tree_test
workspace_stamp = _workspace_stamp
tree_part = _tree_part
