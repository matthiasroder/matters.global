# Architecture

## System overview

Matters is a Python package with a CLI, local web UI, and MCP interface. It
represents outcomes as matters, named boolean resolution conditions, and genuine
prerequisite dependencies. Shared graph behavior belongs in the package;
agent skills describe how to use it.

## Components and responsibilities

- `src/matters/engine.py` computes resolution and graph views.
- `src/matters/storage.py` selects graph paths and encodes primitive state.
- `src/matters/rules.py` validates graph mutations and owns locked transactions.
- `src/matters/cli.py`, `web.py`, and `mcp_server.py` expose the engine to users
  and agents. `sources.py` reads citation sidecars.
- `src/matters/project.py` scaffolds projects. `project_templates/` supplies
  packaged documentation; `project_skills` exposes the first-party skills.
  `project_beads.py` installs and enrolls software tracking.
- `src/matters/beads_verify.py` coordinates submitted-commit checks, independent
  condition review, and documentation review. The owning project supplies checks.
- `src/matters/codex_hooks.py` and `codex_stop.py` provide follow-mode integration.
- `src/matters/matter_pr.py` handles enrolled completion-PR delivery separately
  from condition verification.

## Data flow and interfaces

CLI and agent workflows select a graph, read a consistent revision, and submit
validated changes through the shared rules. Storage persists graph facts as
JSON. Explicit `--state` wins over `MATTERS_STATE`, then marked project discovery
within a Git boundary, then the user default. Source citations live alongside
the graph rather than in its primitive schema.

For software work, Beads records implementation tasks linked to graph conditions.
A submission identifies a base, committed revision, and acceptance tests. The
verifier checks that revision in an isolated checkout and gathers independent
review and documentation evidence. Task closure prompts current-condition
verification; only an authorized graph update changes condition truth.

## Constraints and invariants

Matters owns desired outcomes and their prerequisites. Beads owns implementation
tasks and their progress. Documentation describes system behavior, approaches,
and reasoning. Keep these responsibilities distinct.

A matter resolves only when all its conditions and prerequisites hold. Graph
writes validate identifiers and edges, refuse cycles, and use an advisory lock.
Revision-checked marks refuse stale graph context. Evidence establishes factual
truth; a matching revision only establishes snapshot consistency.

## Important design decisions

Keep the graph schema limited to primitives and compute derived views. Store
implementation narratives and learning history outside it. Initialization
preserves existing files and leaves a new graph empty. See the
[initializer narrative](docs/implementation/project-initializer.md) and
[learning log](logs/2026-12-11-project-initializer.md).

## Running and observing the system

From the repository root, install editable development dependencies with
`python -m pip install -e '.[test,providers,mcp]'` in a virtualenv. Run
`.venv/bin/python -m pytest` for the Python suite, or add `tests/test_project.py`
for the initializer checks. Real initializer integration tests require the
Beads version pinned in `src/matters/project_beads.py` on `PATH`.

Use `matters state-path` to inspect graph selection, `matters show <matter>` for
conditions and prerequisites, and `matters unlock` for eligibility. Verification
and recovery commands are documented in [the verifier guide](docs/beads-verification.md).
