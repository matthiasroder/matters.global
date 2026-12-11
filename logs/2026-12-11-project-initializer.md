# Project initialization and documentation ownership

## Context and related work

The initializer change is described in
[its implementation narrative](../docs/implementation/project-initializer.md).
The reusable repository keeps an empty development graph; initialized projects
define their outcomes through Matters after setup.

## Observations and evidence

The previous `project_files` function generated README goal and completion
prompts independently of its empty graph. No-code initialization skipped the
top-level guidance added after Beads setup. The changed initializer supplies
Matters guidance in both modes and packaged documentation scaffolds.

The host's pre-existing Beads binary rejected `bd init --init-if-missing` during
the first integration run (three code-mode failures; twelve checks passed).
This flag is already required by `project_beads.py`. Use the version and SHA-256
digest pinned there for integration testing, with a temporary tool directory on
`PATH`, rather than changing the user's installed binary.

## Decisions and implications

Keep authoritative goals and completion conditions in Matters. Architecture
describes current behavior; narratives explain substantial implementation
approaches; logs retain material findings and reasoning. Incorporate findings
into current documentation so a new agent need not reconstruct the approach
from history. Preserve existing files and append only absent guidance sections.

## Remaining uncertainty and validation

With checksum-verified Beads 1.3.2 on a temporary `PATH`, the initializer suite
passed all 15 tests. The full Python suite passed all 924 tests in 116.09 seconds.
Commands from the repository root:

```sh
PATH=/tmp/matters-init-tools:$PATH .venv/bin/python -m pytest tests/test_project.py -q --tb=short
PATH=/tmp/matters-init-tools:$PATH .venv/bin/python -m pytest -q --tb=short
```

Built a wheel with `pip wheel --no-deps .`, installed it into a temporary target,
and initialized a no-code project from outside the source checkout. Its logs,
agent guidance, and bundled skills were present; loading code-mode scaffold files
from that installed package also found both architecture and narrative templates.
Checked local links in the new documentation and confirmed AGENTS.md and
CLAUDE.md are byte-identical. `git diff --check` reported no whitespace errors.

Existing projects still need a reviewed update of preserved guidance sections
and copied skills when those instructions change; rerunning init fills missing
files and sections without refreshing existing content.

## Current documentation

Updated the repository README and aligned AGENTS/CLAUDE policies. Added the
architecture overview, narrative guide, and log guide. The same guides are
packaged as initializer templates for new projects.
