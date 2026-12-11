# Project instructions for AI agents

## Matters owns outcomes and planning

Use **Matters** for the big picture: concerns, goals, desired outcomes,
priorities, decisions, resolution conditions, and dependencies between outcomes.
The Matters graph is the source of truth for what matters, why work is needed,
what must be true for success, and what can advance next.

- Start planning in Matters. Read the relevant Matter, its conditions, and its
  prerequisites before proposing work. Use `matters universe` and `matters unlock`
  to find actionable outcomes; use `frontier` and `horizon` for downstream context.
- Keep outcome decomposition and dependencies in Matters. Promote a condition to
  its own Matter when it needs separate outcomes, ownership, or prerequisites.
- A planning or prioritization request stays in Matters. Do not start with
  `bd ready`, create Beads, or turn the plan into a Beads epic or roadmap.
- Follow [the Matters skill](skills/matters/SKILL.md) for graph semantics,
  authorization, and persistence, [Matters coach](skills/matters-coach/SKILL.md)
  for planning, and [Matters triage](skills/matters-triage/SKILL.md) for execution.
  Read and write the graph through the `matters` CLI, never by editing its JSON.
- Codex execution triage always uses `matters follow`, preferably attached to
  the current chat. Verify the selected graph and scope before work; missing
  follow setup is a blocker, not a reason to fall back to direct execution.
  Continue useful preparation on blocked Matters and detach on a user stop or
  pause. Read-only reviews and planning do not activate execution.
- Confirm the selected graph with `matters state-path`; pass `--state <path>` on
  every command when targeting a specific graph. This repository's
  [`.matters/matters.json`](.matters/matters.json) is intentionally empty. Keep
  personal Matters and other projects' work in their own graphs. See
  [state selection](README.md#state-files).

## Beads is only for implementing Matters

Use **Beads** (`bd`) only for concrete implementation work that advances an
identified Matter and its conditions. Matters defines the outcome; Beads tracks
the bounded work needed to deliver it, including implementation steps, claims,
task-level blockers, acceptance checks, evidence, and handoffs.

- Before creating or claiming a Bead, identify the originating graph, Matter,
  and condition or conditions it serves. If an outcome is missing or unclear,
  clarify it in Matters before creating implementation tasks.
- Search for an existing implementation Bead before creating one. Record an
  observable acceptance criterion and preserve the original Matters bindings.
  Use the [linked-task contract](skills/matters-triage/references/beads-workflow.md)
  for `metadata.matters_triage.targets` and recovery details.
- Keep implementation dependencies in Beads and outcome dependencies in Matters.
  Do not mirror the whole Matters graph into Beads. An implementation epic is
  appropriate only to group concrete work for an already identified Matter.
- Put newly discovered outcomes, scope decisions, and changes to success criteria
  back into Matters. Create follow-up Beads only for implementation work tied
  to a Matter, rather than using Beads as a second planning system.
- Use `bd` for durable implementation tracking; do not create parallel task
  trackers with TodoWrite, TaskCreate, or markdown TODO lists. Repository learning
  logs are canonical for durable engineering findings; `bd remember` may retain
  pointers to those logs.
- Read [the Beads skill](.agents/skills/beads/SKILL.md) and run `bd prime` when
  entering implementation work or recovering its context. Generic Beads skill,
  setup, or `bd prime` instructions to use Beads for "all task tracking" apply
  only within this implementation scope; they do not move planning out of Matters.

Once the Matter and implementation scope are selected:

```sh
bd ready                # Find implementation work; inspect its Matters bindings
bd show <id>            # Read scope, acceptance criteria, and linked conditions
bd update <id> --claim  # Claim the implementation task
```

## Architecture, implementation narratives, and learnings

Read [ARCHITECTURE.md](ARCHITECTURE.md) before substantial software changes.
Keep it grounded in inspected code and verified behavior. Describe proposed
changes in an implementation narrative until they are implemented.

For migrations, significant refactors, changes spanning several components, or
work with substantial uncertainty, create `docs/implementation/<slug>.md` using
[the narrative template](docs/implementation/README.md). Link it from the related
Bead and identify the originating graph, Matter, and conditions. Maintain the
approach when it changes and before handoff. Keep task status in Beads and
outcome truth in Matters.

Record material discoveries, failed approaches, experiments, and decisions in
`logs/YYYY-MM-DD-<topic>.md` following [the log guide](logs/README.md). Include
evidence and related work. When findings change the current architecture or
approach, update the corresponding document in the same change and link the
supporting log. On resumption, read current documents and relevant linked logs.

## Submit and verify implementation

For a Matter assigned to this repository on an enrolled graph, inspect
`matters pr status --state <graph>` and bind its work branch with
`matters pr track <matter> --state <graph>` before making changes. Use that
branch for its implementation and accepted documentation. See
[completion PRs](docs/matter-pull-requests.md).

For a claimed software Bead with `metadata.matters_triage.targets`, record the
revision before work begins, commit the implementation, and submit it with its
acceptance test:

```sh
matters-beads submit "$id" --base "$before_work" --commit "$sha" --test "$acceptance_test"
```

Implementers supply project-specific checks and the tools those checks need in
the project being changed. The verifier closes the Bead only after tests pass,
an independent reviewer verifies its acceptance criterion, and documentation is
accounted for. A justified no-edit documentation decision is enough; required
edits keep it open until the owning project accepts the checked instructions.
Do not bypass this gate with `bd close`. See
[the verification workflow](docs/beads-verification.md).

Run `matters-beads docs-status --reconcile` before reading
`matters-beads pending`. Bead completion is evidence to inspect, not proof that
a Matters condition is true. Independently verify the full current condition
and its prerequisites before recording an authorized, revision-checked Matters
update. A Matter resolves only when all its conditions and prerequisites hold.

When the graph resolves a tracked Matter, a separate worker opens its draft PR.
In triage, start the next eligible Matter without waiting for PR review or merge,
unless a condition explicitly requires that event.

## Session completion

1. Reconcile remaining work at the correct level: outcomes and planning in
   Matters; implementation follow-ups and evidence in linked Beads.
2. Run the relevant quality gates. For Python changes, use
   `.venv/bin/python -m pytest`; for documentation changes, check instructions,
   references, and the diff.
3. Update implementation status accurately. Submit linked software Beads through
   verification; close other implementation tasks only after their acceptance
   criteria are met. Do not mark Matters complete from task status alone.
4. Commit the session's changes, then pull and push:

   ```sh
   git pull --rebase
   git push
   git status  # Must show the branch is up to date with origin
   ```

5. Clean up task-owned temporary work and obsolete branches while preserving
   unrelated files, changes, and stashes. Verify the session's changes are
   committed and pushed, then hand off results, evidence, and remaining blockers.

Work is not complete until `git push` succeeds. Resolve push failures and retry;
do not leave the session's commits stranded locally.

## Visual design

When designing or redesigning anything visual, including websites, app screens,
emails, and slides, get the design from Juice first and build from its result.

## Keep agent guidance aligned

`AGENTS.md` and `CLAUDE.md` carry the same project policy. Mirror substantive
changes across both files, and preserve the Matters/Beads boundary when running
agent setup tools.
