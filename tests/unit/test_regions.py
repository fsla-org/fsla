"""A KERNEL'S REGIONS BY FUNCTION (tools/regions.py, docs/guides/floors.md#a-kernels-measurements): warpline groups a
profile's samples by line ranges, and a range kept by hand is wrong after the next edit above it, so a kernel declares the
functions a region holds and the build writes the ranges from the sources."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import regions  # noqa: E402

SOURCE = """\
// a kernel's file
inline constexpr int kLanes = 32;

//: declared before it is defined: no region
template <int LEVELS>
__device__ inline int first(const Args& a, int lane);

template <int LEVELS>
__device__ inline int first(const Args& a, int lane) {
  if (lane < kLanes) {
    return second(a);
  }
  return 0;
}

__device__ inline void twice(int* p) {
  *p = 0;
}

__device__ inline void twice(float* p) {
  *p = 0.0f;
}

__global__ void kernel(const Args a) {
  first<2>(a, 0);
}
"""


def test_a_functions_span_is_its_template_line_to_its_closing_brace_and_a_declaration_has_none():
    assert regions.spans_of(SOURCE, "first") == [(8, 14)]
    assert regions.spans_of(SOURCE, "twice") == [(16, 18), (20, 22)]
    assert regions.spans_of(SOURCE, "kernel") == [(24, 26)]
    assert regions.spans_of(SOURCE, "second") == [], "a call is no definition"


def _tree(tmp_path: Path) -> list[Path]:
    (tmp_path / "carry").mkdir()
    (tmp_path / "carry" / "kernel.cuh").write_text(SOURCE)
    return [tmp_path]


def test_a_declaration_is_written_as_warplines_line_ranges(tmp_path):
    declared = {"format": "fsla-regions/1", "regions": {"work": ["carry/kernel.cuh:first..twice", "plan/model.h"],
                                                        "entry": ["carry/kernel.cuh:kernel"]}}
    assert regions.written(declared, _tree(tmp_path)) == {
        "format": "warpline-regions/1",
        "regions": {"work": ["carry/kernel.cuh:8-22", "plan/model.h"], "entry": ["carry/kernel.cuh:24-26"]}}


@pytest.mark.parametrize("span, said", [
    ("carry/kernel.cuh:third", "defines no function 'third'"),
    ("carry/other.cuh:first", "carry/other.cuh is under none of"),
    ("carry/kernel.cuh:kernel..first", "before 'kernel' begins"),
])
def test_an_unknown_file_or_function_or_a_backward_span_is_refused_by_name(tmp_path, span, said):
    with pytest.raises(SystemExit, match=said):
        regions.resolve(span, _tree(tmp_path))


def test_every_kernels_declared_regions_resolve_against_the_tree():
    """Each kernel's declaration beside it names functions its sources define: a renamed function fails here, with no
    device."""
    roots = [ROOT / "csrc" / "fsla" / "src", ROOT / "csrc" / "fsla" / "src" / "common"]
    declared = sorted((ROOT / "csrc" / "fsla" / "src").glob("*/*.regions.json"))
    assert declared, "a built kernel declares its regions"
    for path in declared:
        import json

        written = regions.written(json.loads(path.read_text()), roots)
        assert written["regions"], path
