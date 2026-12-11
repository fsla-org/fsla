"""THE C++ AND CUDA FORMAT, one declared clang-format over `csrc/fsla`: the check (`//csrc/fsla:clang_format`) and the
target that applies it (`bazel run //tools:format`) run the SAME binary, the graph's own (`//bazel:clang_format`, the
`clang-format` wheel of `requirements.lock`, its path handed in by `--clang-format`) and the same `.clang-format`, named by
path (`--style=file:<path>`), so no `clang-format` of the machine's PATH is ever run.

    bazel run //tools:format                    # rewrite every tracked source of csrc/fsla to the format
    bazel test //csrc/fsla:clang_format         # the check: a source the format would change fails it

The check walks the sources its test was handed (the runfiles' `csrc/fsla`); the apply reads the checkout's tracked files
(`git ls-files`), so an untracked scratch file is never rewritten.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SUFFIXES = (".cu", ".cuh", ".cpp", ".h", ".hpp")
SCOPE = "csrc/fsla"


def sources(root: Path, tracked: bool) -> list[str]:
    """The format's files under `SCOPE`, sorted, relative to `root`: the tracked ones of a checkout, or every one a test's
    runfiles hold (symlinks followed)."""
    if tracked:
        listing = subprocess.run(["git", "ls-files", "-z", "--", SCOPE], cwd=root, check=True, capture_output=True, text=True)
        listed = listing.stdout
        names = [n for n in listed.split("\0") if n]
    else:
        names = [str(p.relative_to(root)) for p in (root / SCOPE).rglob("*") if p.is_file()]
    return sorted(n for n in names if n.endswith(SUFFIXES))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--clang-format", required=True, help="the declared clang-format binary")
    parser.add_argument("--check", action="store_true", help="refuse a source the format would change, rewriting none")
    parser.add_argument("--checkout", default=".", help="the tree's root: where `.clang-format` and `csrc/fsla` are")
    args = parser.parse_args()
    root = Path(args.checkout).resolve()
    files = sources(root, tracked=not args.check)
    if not files:
        print(f"no {SCOPE} source found under {root}", file=sys.stderr)
        return 1
    mode = ["--dry-run", "--Werror"] if args.check else ["-i"]
    status = 0
    # in batches, so a long file list stays under the argument limit
    for start in range(0, len(files), 200):
        command = [args.clang_format, f"--style=file:{root / '.clang-format'}", *mode, *files[start:start + 200]]
        run = subprocess.run(command, cwd=root)
        status = status or run.returncode
    return status


if __name__ == "__main__":
    sys.exit(main())
