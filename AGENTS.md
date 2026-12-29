# Working in FSLA

Blake owns kernel design decisions. If a rule or design is still under discussion, answer the question
and stop. Phrases such as "idk", "I guess" and "thoughts?" keep the discussion open. Build only the
approved design. Check kernel claims against this worktree's source and cite a searchable symbol.
Mark unchecked claims unverified.

Before starting a component or changing scope, run `python3 tools/agent_rules.py PATH...` from the
checkout root on the affected paths. Read the applicable rules and specs and the relevant implementation
guides. See `docs/README.md` for the map. Keep the design and contracts in the specs and the implementation
strategy in the guides. Update them with approved decisions.

For kernels, follow `docs/rules/kernels/process.md`. Check work ownership, batching, dependencies and
the compiled program for each active role, including supporting work in a partial measurement.
Bring each complete component near its instruction and execution floors before adding another.
Proceed with an open performance gap only on Blake's explicit decision, recorded with the evidence,
reason and follow-up. Keep the target fixed. Identify stubs and limit conclusions to what ran.
Use Bazel for GPU work. Use the repository worktree tool and never bypass Git checks.
Never run a GPU program by hand, take a device lock or run an unscoped
pytest over the tests tree. Write commit subjects that describe the change without work codes.

## Resuming work

On startup, resume or compaction, reread AGENTS.md. Verify the worktree, branch, changes and latest
user instructions. Read the current scratch handoff if present at the path printed by
`git rev-parse --git-path agent-handoff.md`. Rediscover and read the rules, specs and guides for the
active component. Check them against the source before continuing. Identify the approved design,
what actually runs, the last verified result and the next authorized step. Resolve discrepancies
before building. Keep that handoff current after decisions, measurements and changes of direction.
