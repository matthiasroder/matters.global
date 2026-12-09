---
name: matters-triage
description: Work through eligible conditions in a Matters graph, verify outcomes, and record completion. Use for graph triage, advancing a target and its prerequisites, or resuming a triage run.
---

# Matters triage

Read [matters](../matters/SKILL.md) for graph semantics, persistence and authorised execution. Identify what can advance in the selected graph, act, verify the outcome, record verified conditions and refresh eligibility.

## Scope and authority

An explicit request to run triage or complete work on an identified graph or branch activates the base skill's authorised execution mode, within the user's limits. Reviews and dry runs only inspect and report. A request for a plan authorises planning, with a durable plan written only when requested.

State the selected scope and limits briefly. When asked to work toward one target, include its transitive prerequisites unless the user narrowed the scope. Read prerequisites beyond an explicit boundary for context. Check existing authorisation before taking external or destructive action. If authorisation or access is missing, defer that action and continue useful independent work.

## Establish the run

Select the graph using the user's path, otherwise the verified project wrapper, `MATTERS_STATE`, or CLI default. Confirm with `state-path`, resolve to an absolute canonical path, and require an existing file. Pin the command route and graph for the run. Preserve any graph selection fixed by a wrapper.

**Codex execution triage always uses follow mode.** A request to execute triage authorises follow mode within the same graph, work scope, action authority and user limits; it needs no separate opt-in. Read-only reviews and planning remain read-only and do not activate an execution loop. For execution or durable planning, use [the Beads workflow](references/beads-workflow.md) when the user requests linked task tracking, resumes a Beads-backed run, or the work belongs to a project that requires it.

Before implementation, attach follow mode to the current Codex chat and verify its status. For one target, its scope includes that target and its transitive prerequisites. For an explicitly requested whole-graph run, use `--all` without creating a synthetic root Matter:

```sh
matters follow <matter-id> --state <canonical-path> --attach
matters follow --all --state <canonical-path> --attach
matters follow --status
```

Attachment uses `CODEX_THREAD_ID` or `CODEX_SESSION_ID`. If neither is set, use the current chat's ID for attachment and pass the same ID for status and detach.

```sh
matters follow <matter-id> --state <canonical-path> --attach --session-id <id>
matters follow --status --session-id <id>
matters follow --detach --session-id <id>
```

Use `--directory <workspace>` when the hook belongs to a different work directory. Use that same directory for attachment, status and detach. Check that the active run has the intended canonical graph and scope before doing work. Reuse an already active matching run on resumption.

Attach installs the project `Stop` and `Interrupt` handlers while preserving unrelated hooks. Per-session run state lives under `.codex/matters-follow/`. Codex requires the user to review and trust new or changed hook definitions through `/hooks` or the desktop hook-review UI. A configured handler and passing protocol tests do not establish that Codex has trusted and executed it in this chat. If attachment or the required hook execution is unavailable, report the setup blocker; do not silently fall back to direct execution.

Outside a Codex session, `matters follow <matter-id> --state <canonical-path>` launches the CLI with follow mode. Agents must prefer attachment to preserve the current chat's constraints and must not implicitly start another chat. Use `--launch` only when a separate CLI session is requested. Pass `--max-continuations <n>` only for an explicit user limit; follow mode has no default continuation cap.

The continuation loop must keep looking for executable work and useful preparation on blocked Matters. A turn that has not made a condition true is not a reason to stop. Labels suggesting human input or an external event help prioritize inspection; they do not prove that all preparation is exhausted. When no in-scope work can advance, explain the exact missing input or event and put `[MATTERS_WAITING]` on the final line. The first such report causes one continuation to audit the remaining scope, including blocked-Matter preparation. A repeated genuine wait for the unchanged scope may yield after that audit.

Respect a user stop or pause immediately. Before yielding, detach the current run with `matters follow --detach` using the same explicit session ID and workspace when applicable. The `Interrupt` handler also deactivates the loop. Follow mode preserves the user's action limits and never substitutes for permission, evidence, task verification or revision-checked graph updates.

## Read and select work

Use `unlock --json` and `show <matter> --json`; `list --json` can help identify scope. The unresolved set is the union of `unlock.universe` and `unlock.blocked`. `unlock.items` has details only for universe matters, so inspect blocked matters with `show` too. Include relevant prerequisites. Derive eligibility from the full graph before filtering work to scope.

The `revision` fields of `unlock` and every `show` used in one planning or verification pass must match. If a read differs, refresh that pass. Repeated edits that prevent a consistent pass defer planning or marking until a stable view is available. If the CLI lacks revisions or `mark --expected-revision`, report the required CLI update and defer revision-dependent planning and marks. Use the CLI for graph reads and writes.

For every false condition, identify a concrete acceptance check and classify the next move:

- **Complete:** already supported by evidence, or satisfiable and verifiable with current inputs and authority.
- **Prepare:** useful work is possible, but the whole condition still needs an input or event.
- **Wait:** no useful action remains until a specific input, decision or prerequisite changes.
- **Failed:** an attempt failed; retain evidence and a concrete recovery trigger.

Prefer executable universe work, then independent work or useful preparation on blocked matters. A dependency prevents the matter from resolving; it does not forbid all work on its own conditions. Do not assume a prerequisite's outcome. A blocked matter whose own conditions are already true needs no invented task.

Use downstream impact, remaining blockers, effort and confidence to choose a bounded useful batch, with stable matter/condition order breaking ties. `impact` counts descendants, not immediate unlocks. `agent_can_start` and `needs_human_input` are label heuristics, not decisions about capability or authority. Stored condition order does not create work dependencies.

## Execute

Reuse relevant evidence and artifacts before repeating work. Carry out the selected actions with the available tools and record what was verified. Useful preparation can be delivered while the corresponding condition remains false. Defer failed or waiting work with the evidence and the specific change that would let it advance. Continue independent eligible work within scope.

For software delivery, inspect `matters pr status --state <canonical-path>` before starting work. If the graph has an enrolled PR route, use `matters pr track <matter> --state <canonical-path>` for the owning project before assigning Beads or editing code. Use the returned branch for that Matter's code and accepted documentation. On a mixed graph with `only_tracked`, bind only work explicitly assigned to that repository. Private or unrelated Matters stay off that route. If a dependent Matter needs an unmerged prerequisite's code, carry the prerequisite's verified commit into its branch and test the combined result.

## Verify and reconcile

Reconcile incrementally as evidence becomes available; do not wait for the entire plan to finish. Under authorised execution, verified existing false conditions may be marked true without another approval round. This does not authorise changing criteria, dependencies or scope.

1. Collect results and evidence. Verify the entire condition, including named actors, thresholds and approvals. Use demonstrated behaviour for operational claims and authoritative records for external facts. A linked task's closure triggers condition verification. In an enrolled software workspace, run `matters-beads docs-status --reconcile` to check accepted documentation drafts, then read `matters-beads pending` for the tested commit, independent verdict on each condition, evidence and exact target bindings.
2. Freshly read the exact target and relevant prerequisites at one revision. Revalidate that the evidence still applies to the current condition and, for tracked work, its task binding. Reassess changed wording, reordered or duplicate labels, deleted targets and changed prerequisite context. Defer ambiguous bindings.
3. If already true, report the observation. For a tracked run, journal the intended update, evidence and checked revision before writing. Use the selected command route:

   ```sh
   matters mark <matter> <fresh-condition-ref> true --state <canonical-path> --expected-revision <checked-revision>
   matters show <matter> --json --state <canonical-path>
   ```

4. Verify the read-back and record the result. On a revision conflict, read again and reassess the evidence before retrying. Defer a condition-specific failure while continuing independent work. If graph identity or integrity is uncertain, stop graph writes.
5. Refresh `unlock --json` and choose again. Matters resolve automatically when their conditions and prerequisites resolve; there is no separate matter-completion write. In an enrolled project, resolution automatically queues the draft PR. Continue with the next eligible Matter within the run's scope immediately. Never wait for PR creation, review or merge unless a condition explicitly requires that event. Include PR URLs, pending deliveries or delivery errors in the run report. On resumption use `matters pr reconcile --state <canonical-path>` to recover queued requests.

JSON condition indexes are 0-based; `show` text and `mark` positions are 1-based. `unlock.items[*].false_conditions` are labels, not positions. Use a freshly verified exact unique label or current 1-based position; digit-only labels are parsed as positions. Each mark commits separately and changes the revision, so a later mark needs a refreshed verification pass.

## Resume and finish

On resumption, recover scope and authority from the user request. Use `matters follow --status` with the same explicit session ID and workspace when applicable, and reread the graph. The `Stop` hook deactivates the run with status `scope_changed` if the set of Matters in scope changes. Compare the revised scope with the user's authorisation and obtain approval for any work outside it. Attach or reattach within the authorised scope as needed, and verify that the matching run is active before execution.

Inspect existing evidence before repeating earlier work. Verify the outcome of uncertain external actions before retrying them. For a tracked run, reacquire coordinator ownership and use the recovery table. Unchanged blockers wait for their recorded trigger.

Reconcile any work still in flight and refresh eligibility. Keep follow mode active while useful authorised work remains, including implementation and preparation that need several turns before a condition can be verified. Yield when the selected scope resolves, a full pass and the follow wait audit find no executable work or useful preparation within scope, an explicit user limit is reached, or the user stops or pauses the run. Report verified conditions and resolved matters with evidence, useful preparation, and what would unblock remaining work. Include task and journal references for tracked runs. A genuine wait ends with `[MATTERS_WAITING]` on its own final line; a user stop or pause detaches the run instead.
