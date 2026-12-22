"""THE ARM UNITS' INSTANTIATION HALF (docs/rules/build/one-arm-per-unit.md): a kernel's implementation's kernels are
instantiated only in generated arm units, so the check refuses a kernel a hand-written unit instantiates and passes the same
kernel with its arm list and a host half that only dispatches. Over a made tree; no device."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "lint"))
import lint_standards  # noqa: E402

KERNEL = """template <class Bt, bool LO>
__global__ __launch_bounds__(256, 1) void fam_kernel(const int p) {}
"""
HAND_WRITTEN = KERNEL + """template <class Bt, bool LO>
cudaError_t launch(int grid, cudaStream_t stream) {
  fam_kernel<Bt, LO><<<grid, 256, 0, stream>>>(1);
  return cudaGetLastError();
}
"""
HOST_HALF = """#include "fam/fam_launch.cuh"
cudaError_t dispatch(int grid, cudaStream_t stream) { return host::launch_arm<1>(grid, stream); }
"""


def tree(tmp_path: Path, unit: str, arm_list: bool) -> Path:
    kernel = tmp_path / "csrc" / "fsla" / "src" / "fam"
    implementation = kernel / "hopper"
    implementation.mkdir(parents=True)
    (implementation / "fam_arm.cuh").write_text(KERNEL)
    (kernel / "fam.cu").write_text(unit)
    if arm_list:
        (implementation / "arms.bzl").write_text('FAM_KEY = ("lo",)\n')
    return tmp_path


def test_a_family_a_hand_written_unit_instantiates_is_refused(tmp_path):
    found = lint_standards.check_arm_units_are_generated(tree(tmp_path, HAND_WRITTEN, arm_list=False))
    assert any("has no arm list" in f for f in found)
    assert any("fam.cu:" in f and "<<<" in f for f in found)
    assert any("fam.cu:" in f and "fam_kernel<Bt, LO>" in f for f in found)


def test_a_family_with_its_arm_list_and_a_dispatching_host_half_passes(tmp_path):
    assert lint_standards.check_arm_units_are_generated(tree(tmp_path, HOST_HALF, arm_list=True)) == []


def test_a_family_with_an_arm_list_but_a_hand_instantiated_unit_is_refused(tmp_path):
    found = lint_standards.check_arm_units_are_generated(tree(tmp_path, HAND_WRITTEN, arm_list=True))
    assert found and not any("has no arm list" in f for f in found)


def test_arm_launches_participate_in_the_calls_passes(tmp_path):
    root = tree(tmp_path, HOST_HALF, arm_list=True)
    arm = root / "csrc/fsla/src/fam/hopper/fam_arm.cuh"
    for raw in ("cudaLaunchKernelEx\n(&config, kernel, args)", "cuLaunchKernel(f)", "f<<<1, 1>>>()"):
        arm.write_text(KERNEL + raw)
        found = lint_standards.check_arm_units_are_generated(root)
        assert any("fam_arm.cuh:" in f and "stamp_rows::launch_kernel" in f for f in found)
    arm.write_text(KERNEL + '// cudaLaunchKernelEx\nstamp_rows::launch_kernel<0>(config, kernel, "fam", args);')
    assert lint_standards.check_arm_units_are_generated(root) == []


def test_the_shipped_tree_passes():
    assert lint_standards.check_arm_units_are_generated() == []
