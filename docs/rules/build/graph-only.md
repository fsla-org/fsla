---
id: build/graph-only
rule: Every compile, profile, sanitizer run, build, install and worktree runs through the graph, never a command typed in a checkout.
applies-to:
  - "**"
enforced-by: //:graph_only; the action hook `.claude/hooks/graph_only.py` (both read `tools/lint/graph_only.json`)
---
Tracked code runs no toolkit tool, build tool, install or pytest child outside a graph rule, save what these clauses keep outside, each allowlist entry of `tools/lint/graph_only.json` citing its rule or clause: (a) WHAT RUNS ON A RENTED BOX: a machine's own provisioning is its bootstrap, and a rental's sessions run there, in the one pinned action image. `GRAPH_OVERRIDE=<why>` on a typed command is the stated exception.

## Good

`bazel build //:library`; `bazel --worktree add <path> <sha>`.

## Bad

`nvcc -c carry.cu`; `pip install -e .`; `git worktree add ../x`.
