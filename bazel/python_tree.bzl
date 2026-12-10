"""THE PYTHON PACKAGES' PART OF THE TREE: the call fsla-devtools' `py_targets` writes into each BUILD file of `fsla/` (`tree_part()`, no
arguments), which hands the package's tracked files to devtools' `tree_part` under the name `tracked`."""

load("@fsla_devtools//bazel:defs.bzl", _tree_part = "tree_part")
load("@fsla_tree//:tree.bzl", "TRACKED")

def tree_part():
    """`:tracked`, `:tracked.python` of this package (`native.package_name()`'s tracked files, `@fsla_tree`)."""
    _tree_part(name = "tracked", files = TRACKED[native.package_name()])
