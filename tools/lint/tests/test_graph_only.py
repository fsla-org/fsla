"""The action hook (fsla-devtools' `fsla_devtools.hooks.graph_only`, run by .claude/hooks/graph_only.py) refuses a toolchain or
install command typed in a checkout and names the graph target that runs it, from this repository's declaration
(tools/lint/graph_only.json); a `bazel` command, a quoted word, a pipe's argument and the override pass."""
from pathlib import Path

import pytest
from fsla_devtools import graph_policy
from fsla_devtools.hooks import graph_only

ROOT = Path(__file__).resolve().parents[3]
REDIRECTS = graph_policy.load(ROOT / "tools" / "lint" / "graph_only.json").redirects


def run(command):
    return graph_only.decide(command, REDIRECTS)


@pytest.mark.parametrize("command,target", [
    ("nvcc -arch=sm_90a x.cu", "//:library"),
    ("/opt/cuda/bin/cuobjdump -sass f", "//:static_manifest"),
    ("ptxas -arch=sm_90a x.ptx", "//:listing"),
    ("nvdisasm f.cubin", "//:static_manifest"),
    ("ncu --metric m ./x", "//csrc/fsla/src/<kernel>:inspect"),
    ("nsys profile ./x", "//csrc/fsla/src/<kernel>:time"),
    ("compute-sanitizer ./x", "//csrc/fsla/src/<kernel>:sanitize"),
    ("cmake -B build", "//:library"),
    ("cd build && make -j8", "//:library"),
    ("ninja -C build", "//:library"),
    ("pip install x", "//:dev_env"),
    ("uv pip install x", "//:dev_env"),
    ("python3 -m pip install -U x", "//:dev_env"),
    ("CUDA_VISIBLE_DEVICES=0 sudo ncu ./x", "//csrc/fsla/src/<kernel>:inspect"),
    ("echo ok; /usr/local/cuda/bin/nvcc x.cu", "//:library"),
    ("x=$(nvcc --version)", "//:library"),
    ("git worktree add ../w origin/master", "bazel --worktree add"),
    ("git -C /tmp/repo worktree add -b x ../w HEAD", "bazel --worktree add"),
    ("cd r && git worktree remove --force ../w", "bazel --worktree remove"),
    ("cargo test", "bazel --heavy -C"),
    ("cd ../nativelink && CARGO_TARGET_DIR=/mnt/t cargo test -p nativelink-store", "bazel --heavy -C"),
    ("cargo +nightly --locked clippy --all-targets", "bazel --heavy -C"),
    ("nice -n 5 cargo build --release", "bazel --heavy -C"),
    ("timeout 3600 cargo nextest run", "bazel --heavy -C"),
    ("systemd-run --user --scope -- cargo build", "bazel --heavy -C"),
])
def test_a_toolchain_or_install_command_is_refused_with_its_target(command, target):
    out = run(command)
    assert out["permissionDecision"] == "deny" and target in out["permissionDecisionReason"]
    assert "GRAPH_OVERRIDE" in out["permissionDecisionReason"]


@pytest.mark.parametrize("command", [
    "bazel run //tools:kernels -- nvcc",
    "bazel build //csrc/fsla/src/carry_plan:inspect",
    "bazelisk test //csrc/fsla/src/carry_plan:sanitize -- nvcc",
    'echo "nvcc is a compiler"',
    "git log | grep nvcc",
    "grep -rn 'pip install' docs",
    "cat > f.txt <<'EOF'\nnvcc x.cu\nEOF",
    'GRAPH_OVERRIDE="probe" nvcc -arch=sm_90a x.cu',
    "nvcc --version  # GRAPH_OVERRIDE=probe",
    "pip list",
    "python3 -m pytest tests/integration",
    "ls /opt/cuda/bin/nvcc-notes",
    "git commit -m 'make it so'",
    "git worktree list",
    "git worktree prune",
    "bazel --worktree add ../w HEAD",
    "bazel --heavy -C ../nativelink -- cargo test",
    "systemd-run --user --scope --slice=fsla-build.slice -- cargo test",
    "cargo fmt --check",
    "cargo metadata --format-version 1",
    'echo "cargo test"',
    'GRAPH_OVERRIDE="nothing else builds" cargo test',
])
def test_a_graph_command_text_or_override_passes(command):
    assert run(command) is None
