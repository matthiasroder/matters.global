# Beads linkage and recovery

Use this contract for Beads-backed planning, execution and resumption. Beads stores tasks, ownership, dependencies, blockers, attempts and work evidence. The triage journal records graph linkage and reconciliation events.

## Start a tracked run

Resolve and pin the workspace with `bd where --json`. Use `bd -C <workspace>` or the verified database route, and follow the installed Beads guidance and `bd prime`. If Beads is unavailable, report the blocker for the tracked run. Graph inspection is still available.

For durable planning or execution on a POSIX host, choose a run ID and acquire the coordinator lock in a retained interactive tool session:

```sh
python3 <skill-directory>/scripts/coordinator_lock.py --state <canonical-path> --run-id <run-id>
```

Require the acquired JSON response and a still-running session. Stdin EOF releases the lock. On contention, defer new planning and writes until the coordinator releases it. The lock coordinates local triage agents on one host. If the holder exits unexpectedly, pause new assignments and graph writes, reconcile workers, and reacquire before continuing. On finish or interruption, settle delegated work and record its state, then release with Ctrl-C or stdin EOF. Leave the lock file in place.

Keep the journal outside the graph and installed skill, preferably at `triage-runs/<run-id>.jsonl` alongside the graph. Beads holds the task backlog. Reviews and dry runs only read.

## Pin and reuse

Record the graph's canonical path, scope, pinned Beads workspace/database, command routes, run ID and user-authorised limits at the start of the journal. Resolve Beads redirects with `bd where --json`. A cross-workspace task reference is the workspace/database plus issue ID, never just the issue ID.

Search all statuses, including completed, cancelled/superseded and deferred tasks. The default list limit is not exhaustive:

```sh
bd -C <workspace> list --all --limit 0 --json
```

Filter by metadata/labels where useful, then inspect candidate issues with `show`. Search for both exact recorded task keys and existing work that serves the same acceptance criterion. If several records match, reconcile them rather than creating another. Task closure is not a reason to discard evidence or automatically create a replacement.

Only the coordinator creates/reuses tasks. The local coordinator lock prevents competing triage planners; per-task claims do not. Do not assume `external-ref` is unique or that repeating `create --id` is a safe create-if-absent operation.

Create tasks for concrete actions with acceptance criteria. A task may serve several conditions and several tasks may contribute to one. Group a substantial plan in an epic when useful. The coordinator owns graph writes. Workers get explicit task and resource ownership, acceptance checks, and authority boundaries. Workers return evidence through their assigned Beads. Run independent tasks in parallel when resources and dependencies permit it.

## Task metadata

Choose a stable task key once for a new action and record the intended creation in the journal before calling Beads. Include metadata in the initial `bd create`, so recovery can find a task even if the response is lost. Use structured JSON from a file to preserve quoting:

```sh
bd -C <workspace> create 'Concrete action' --type task \
  --acceptance 'Observable result that completes this task' \
  --metadata @<metadata-file.json> --json
```

Use a namespaced metadata object and an array of condition targets. For example:

```json
{
  "matters_triage": {
    "schema_version": 1,
    "task_key": "a-stable-unique-key-for-this-action",
    "created_in_run": "run-id",
    "targets": [
      {
        "state_path": "/absolute/path/to/matters.json",
        "matter_id": "customer_offer",
        "condition_label": "Customer has approved the offer",
        "condition_position": 1,
        "observed_condition_labels": ["Customer has approved the offer"],
        "source_revision": "revision-from-the-coherent-read",
        "role": "prepares"
      }
    ]
  }
}
```

`condition_position` is the observed **1-based** position, not a permanent identifier. `observed_condition_labels` retains the whole ordered label list to expose insertion, deletion, reorder and duplicate ambiguity. `source_revision` identifies the original graph facts; it is not the revision to reuse for a later mark. Valid roles are `satisfies`, `contributes`, and `prepares`; even `satisfies` requires current-condition verification.

Store the task's acceptance criterion in Beads' acceptance field. Evidence notes must identify the observed result, the check performed and artifact/record locations. Use several targets when a task serves multiple conditions. Conditions do not have stable IDs: preserve the original binding, and record any reviewed remapping and its reason rather than overwriting its provenance silently. Relevant prerequisite changes require evidence reassessment even if the labels still match.

For an existing task, preserve unrelated metadata and add the linkage only after inspecting its current data. Do not replace an entire metadata object with stale data. Keep tasks in their existing useful hierarchy; a resumed run does not need a new epic or a reparenting of reused tasks.

Always use explicit issue IDs:

```sh
bd -C <workspace> update <issue-id> --claim
bd -C <workspace> show <issue-id> --json
bd -C <workspace> close <issue-id> --reason 'Acceptance verified; evidence: <location>'
```

Claims coordinate work on one task; use distinct worker identities or coordinator-managed assignment so different workers do not appear to own the same task. A failed claim is not permission to execute anyway. Keep actual task dependencies in Beads; do not blindly mirror Matters edges, because useful preparation can precede resolution of a prerequisite matter.

Close a Bead after recording evidence that its own acceptance criteria are met. Preserve partial work, failures and blockers in Beads. Verify the full current graph condition before marking it true. Cancelled, superseded and duplicate tasks require their own independent evidence before they can support any completion mark.

## Reconciliation journal

Write JSONL events outside graph state and installed skills. Retain only what is needed to recover:

- Run binding: graph, scope, Beads route, instruction authorising work, limits.
- Creation intent and result: stable task key and full workspace-qualified Bead reference.
- Condition binding/remapping and evidence references.
- Mark intent: exact current label/position, checked revision and the acceptance evidence.
- Mark outcome/read-back, conflicts, recovery observations and run stop/release.

Persist evidence in Beads and the intended graph update in the journal **before** marking. Never treat the journal as authority or the graph's current state. There is no transaction spanning Beads, graph state, the journal and external systems. Each graph mark is an independent commit; reconcile actual state on recovery.

## Recovery decisions

| Observed state | Next action |
|---|---|
| Creation response was lost | Search all statuses for the recorded task key before retrying creation; reconcile multiple matches. |
| Artifact exists but task is open | Verify the artifact against task acceptance, then record/close without repeating successful work. |
| Task is closed but condition is false | Inspect closure reason and evidence, then verify the whole current condition. Preparation or cancellation alone does not justify a mark. |
| Mark response or journal outcome was lost | Reread the graph. If true, record observed truth; do not rerun work or invent attribution. If false, reassess evidence before a new checked mark. |
| Condition binding or relevant prerequisites changed | Review the new criterion/context and explicitly rebind only when justified. Ambiguity leaves the condition unmarked. |
| Bead reopened or a prior result was invalidated | Review the evidence and scope; do not automatically set a Matters condition false. That change follows the base skill's normal persistence rules. |
| External action may have succeeded | Inspect the external record before retrying. If the outcome is unknown, defer and retain the uncertainty. |
| Coordinator lock holder exited | Pause new work and writes, settle outstanding workers, then reacquire before resuming. Never remove a lock file to bypass ownership. |

Keep retries bounded and record what new input or event permits another attempt. A task can be fully complete while its condition remains false; a condition can be true while its matter remains blocked. Report these states accurately.

## Verification for software Beads

A workspace can enroll in commit-based checks with `matters-beads install`.
Keep the existing workflow for tasks that don't produce code. For a linked
software Bead in an enrolled workspace, claim the issue, commit the work,
and submit the specific tests that demonstrate its entire acceptance criterion.
For example, from the workspace root:

```sh
matters-beads submit "$id" --base "$before_work" --commit "$sha" --test tests/test_feature.py::test_customer_flow
```

Submission attaches a blocking gate before changing the status to
`awaiting_verification`. Passing tests start a fresh independent reviewer. A
`met` Bead verdict with recorded evidence starts documentation review.
The reviewer records a justified no-edit decision or identifies the needed
edit for a documentation writer. Required edits keep the Bead open until
the owning project accepts the checked changes. If a decision is uncertain,
resolve the missing fact and use `matters-beads resume "$id" --retry`. The implementing project supplies any
checks needed to observe its behavior. A failed, unproven or blocked
review keeps the gate open. Use the submitted result
or the Bead comment to find the test log. Submit a fixed commit after a
failure. Repeated updates reuse the same result. Use `--retry` only to repeat a
failed identical submission, for example after fixing the local test environment.

Choose focused acceptance tests for the whole task and its affected interfaces.
Run broad regression checks at meaningful integration points, especially for
shared contracts, persistence or dependency changes. Finish a useful batch and
keep its submitted code stable while gates settle. Several tasks at one revision
can share identical repository checks when the project enables `shared_checks`
and declares its stable environment inputs; acceptance tests, independent
verdicts and documentation decisions remain task-specific. Inspect existing
receipts before resubmitting. A reviewer timeout on unchanged work should use
the review-only retry, not a new submission that repeats passed tests. Metadata
or prose changes need relevant checks and current binding review, rather than
automatically repeating unrelated application tests. See the verification guide
for sharing configuration and invalidation limits.

At the start of a tracked run, on resumption, and after software work returns,
run `matters-beads docs-status --reconcile`, then read `matters-beads pending` in the enrolled workspace. Each item includes
the Bead criterion, tested commit, independent per-condition verdicts, observations, original bindings and a
fresh view of the triggering nodes and outstanding prerequisites. Apply the
normal condition verification and revision-checked marking rules above.
For example, a passing integration test can leave a deployment condition
outstanding. Record the actual conclusion, even when a condition stays open:

```sh
matters-beads reviewed "$id" --commit "$sha" --evidence "$condition_review"
```

This acknowledges the handoff. Only a separate, verified Matters mark changes
condition truth. See [installation and recovery](https://github.com/matthiasroder/matters.global/blob/main/docs/beads-verification.md).


## Hand off a completed Matter

For software work with an enrolled PR route, give workers the Matter's tracked
branch. Checked documentation can be accepted there when the owning project
enables it. After independent verification, mark the exact condition and
refresh eligibility. A Bead closing by itself cannot trigger the completion
PR. Resolution queues one draft with the verified conditions, even when the
last change was to a prerequisite. Continue triage while the PR is pending.
Use `matters pr status --state <canonical-path>` for URLs or delivery errors.
