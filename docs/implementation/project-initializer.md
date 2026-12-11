# Initialize projects with clear documentation responsibilities

## Related Matter and Beads

Project initialization directs authoritative outcome planning into Matters and
preserves engineering context for future agents. Its scope is to remove
duplicate outcome prompts, scaffold architecture and implementation
narratives, establish learning logs, provide guidance in both modes, report graph
selection, and verify preservation and adoption. The repository's development
graph is intentionally empty. Project outcomes and linked Beads are defined
through Matters after setup; this document describes the reusable initializer.

## Context and orientation

`src/matters/project.py` creates missing files, copies packaged skills, installs
hooks, and enrolls code projects in Beads verification. `project_beads.py` owns
the Beads subprocesses. `cli.py` prints the result. `project_templates/` supplies
documentation resources included in built packages through `pyproject.toml`.

The old README asked for a goal and completion criteria while initializing an
independent empty graph. No-code projects received skills but no top-level
project guidance. The new scaffold directs outcome planning into Matters.

## Approach and rationale

The README provides navigation and operating instructions. Architecture documents
the inspected current system. A substantial change's narrative explains its
approach and verification. Logs retain evidence and reasoning. Beads retains
implementation progress; Matters retains outcome truth.

Create files only when missing. Append missing guidance sections to existing
agent files without replacing their content. This allows no-code projects to
gain software instructions later and retains user edits on repeated setup.
Revised existing sections and copied skills require reviewed adoption, documented
in the main README.

## Milestones and observable results

First, initialize a no-code project: it has an empty selectable graph, Matters
guidance in both agent files, and learning-log instructions without requiring
Git or Beads. Then initialize a code project: it additionally has architecture
and narrative scaffolds, software guidance, and the existing verification setup.
Finally, repeat initialization and upgrade no-code to code: custom content stays
intact and guidance does not duplicate. Graph selection reporting agrees with
commands run from the destination, including environment overrides.

## Verification

From the repository root run `.venv/bin/python -m pytest tests/test_project.py -q`
with pinned Beads on `PATH`. The tests inspect generated files, exercise the
real Beads enrollment, preserve staged changes and custom documents, check
no-code upgrades and graph selection, and refuse symlink destinations before
writing. Run `.venv/bin/python -m pytest` for integration regressions. Build a
wheel and initialize a project from its installed contents to verify packaged
templates and skills are usable outside an editable checkout.

## Recovery

Initialization leaves existing documents and graph facts intact. After correcting
a missing tool or conflicting destination, rerun it to fill missing files. A
partially completed setup may have written scaffolds before a later integration
failed; review existing sections rather than deleting project data. Guidance is
added by section heading, so manual updates to existing sections are deliberate.

## Related decisions and discoveries

See [the initializer learning log](../../logs/2026-12-11-project-initializer.md)
for the documentation ownership decision and Beads-version test prerequisite.
The implementation adds documentation and guidance without adding graph fields
or automatically creating project outcomes. Verification results are recorded
in that log before final handoff.
