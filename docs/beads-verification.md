# Verify a Bead before closing it

`matters project init` enrolls code projects automatically. It installs the
Beads update hook and writes a starter pytest configuration. For an existing
Beads workspace you can also enroll it manually. A central
workspace can track several code repositories. A repository that only supplies
code needs its usual tests and no Beads hook. The configuration in
[`beads-verification.json`](../beads-verification.json) uses the existing
Matters test suite.

## Enroll a workspace

1. Install this version of `matters-global`, Beads 1.3.2, and an
   authenticated Codex CLI supporting ephemeral exec, structured output and
   isolated configuration (tested with 0.174.0).
   The package supplies `matters-beads`. Use a POSIX host.
2. In the workspace owning the `.beads` directory, define the trusted local
   repositories and test commands in `beads-verification.json`. Paths are
   relative to the workspace root or absolute. The default readable graph
   is `.matters/matters.json`. Set `graphs` to an array of graph paths when
   a central workspace serves several graphs.
3. Run `matters-beads install`. It snapshots this configuration locally,
   preserves existing custom statuses, and installs an executable
   `.beads/hooks/on_update` with the verifier's installed interpreter. It
   refuses to overwrite an unrelated hook. Repeat installation after changing
   the configuration or moving the interpreter. Other workspaces are unaffected.

```json
{
  "repositories": {
    "app": {
      "path": "../app",
      "checks": [["{repo}/.venv/bin/python", "-m", "pytest", "-q"]],
      "acceptance_check": ["{repo}/.venv/bin/python", "-m", "pytest", "-q", "--junitxml={junit}", "{test}"]
    }
  }
}
```

Commands are argument arrays. In repository and acceptance checks, `{python}`
selects the verifier's Python interpreter, which includes pytest. Each runs in a disposable local clone at the
submitted commit, with a temporary home and a limited environment. `{repo}`
refers to the enrolled source checkout, for tools such as its virtualenv.
Test code and input files should come from the disposable checkout. A check
that produces JUnit XML can use `{junit}` as its report path. This repository uses
this to reject empty and skipped acceptance tests. Enroll
only trusted local projects and commits. This runs code as the current OS
user and provides no security sandbox for third-party pull requests.

When upgrading an older enrollment, remove unsupported keys from `review`.
Only `review.experiments` is supported. Run `matters-beads install` again and
resubmit open software Beads with the original pre-work `--base`, current
commit and acceptance test. Closed Beads keep their original result.

## Submit and verify

1. Claim the Bead and record the commit before the first change (for example,
   `before_work=$(git rev-parse HEAD)` in the implementing repository). Give it an observable acceptance criterion and its original
   [Matters condition bindings](../skills/matters-triage/references/beads-workflow.md#task-metadata).
2. Commit the work in its code repository. Choose tests that establish the
   whole Bead criterion. If the criterion requires external evidence, retain
   the existing evidence-based triage path. A passing code test cannot
   establish an external event.
3. From the Beads workspace, submit the commit and one or more test selectors.

```sh
matters-beads submit "$id" --repo app --base "$before_work" --commit "$sha" \
  --test tests/test_checkout.py::test_receipt_after_payment
```

For one enrolled repository, `--repo` is optional. `--commit` defaults to its
HEAD. The submit command records the binding, creates or reuses the gate, and
sets the status. The hook wakes a verifier. The submit command also waits for
the result, so a missed hook during submission cannot lose the job. A bare
status change on an unregistered issue does not enroll it.

The shared verifier runs the repository checks and the selected Bead tests.
If they pass, a fresh Codex session reviews the task before it can close.
It receives the submitted commit, task criterion, linked conditions and test
summary. Its [role](../.codex/agents/condition-reviewer.toml) comes from the
installed package. The reviewer can inspect tracked source and run checks
supplied by the implementing project. It cannot run arbitrary shell commands,
write to Beads or change the graph. One session returns a verdict for the
Bead and one for each linked condition. A failed or unproven Bead, unavailable
reviewer, malformed verdict or missing evidence keeps the gate open.
A matching `met` verdict with recorded observations starts the documentation
review. The verifier closes the gate and Bead together once that review is complete. Other live blockers or open children
still prevent closure. A Beads operator with override authority can bypass a gate.

Each verdict's `observations` array contains exact IDs returned by the review
tools: one bare `obs-` ID with twelve lowercase hexadecimal characters per
element. Explanations belong in `finding`, and corrective actions belong in
`next_check`. The generation schema rejects explanatory suffixes, combined
IDs and extra whitespace. The verifier still checks every ID against the
same review session's recorded trace and requires the appropriate source or
experiment evidence. It does not repair malformed references.

This syntax constraint keeps reviewer version 2 and valid existing receipts
compatible. The schema and runtime role come from the installed package;
editing the repository's agent mirror alone does not update a verifier.
Install the tested package between review attempts. A malformed response
remains `review_blocked`; retry it using the submission command described
below so a fresh review can reuse passing checks.

## Project-specific checks

### Choose the scope of testing

Choose acceptance tests for the task's complete behavior and its affected
interfaces. During development, run these focused checks first. Run broader
regression checks for changes to shared contracts, persistence, dependencies or
workflow integration, and verify the final combined revision before delivery.
Several tasks delivered at that revision can share the same repository-check
evidence; the number of tasks is not a reason to repeat an identical full suite.
Keep the submitted code stable while its verification and documentation gates
settle. A defect repair needs a new submission; a reviewer timeout on unchanged
code can reuse passed checks through the review-only retry below.

The enrollment's `checks` are common regression commands; `acceptance_check`
runs separately for each submitted selector. A full pytest suite is a useful
common check, not a universal requirement for every kind of change. Projects
choose appropriate common checks and documentation checks. Metadata or prose
changes do not automatically justify rerunning unrelated application tests,
but executable examples and changed graph bindings still need their own checks.

### Share identical repository checks

Enable sharing only for checks whose external inputs can be declared and kept
stable. Add this to the repository entry, then repeat `matters-beads install`:

```json
"shared_checks": {
  "inputs": [".venv"],
  "epoch": "local-runtime-1"
}
```

`inputs` is a nonempty array of literal files or directories, relative to the
enrolled repository or absolute. Include the environment used by the command,
external tools and libraries, and any data read outside the submitted checkout.
Directory fingerprints include nested files and resolved symlink targets;
inode, size, mode, modification time and change time detect local changes.
The verifier also fingerprints its interpreter and each check executable and
includes the check commands, timeout, limited execution environment and host
runtime in the key. An optional `epoch` invalidates evidence after an external
change not represented by these files. Do not enable sharing for checks of live
services or other changing state that cannot be represented this way.

A local shared lock makes concurrent tasks at the same immutable commit wait
for one repository-check run. Passing results and their hashed logs are stored
under `.beads/matters-verification/repository-checks/`. The task log includes
the common output and identifies reuse. When a shared receipt is available,
the task result records the shared key and the path to `checks.log`. The
shared receipt is `result.json` alongside that log. Changed commits, commands,
declared inputs or runtime fingerprints get a new key. Changed inputs during
execution prevent caching. Failed, interrupted, missing or corrupt results
are not reused.

To request a fresh common check run for an open Bead at the same commit, set
`shared_checks.epoch` to a new value, run `matters-beads install`, and resubmit
with the original base, commit and test selectors. Invalidating shared evidence
affects the next execution of repository checks. Resuming the existing
submission can still reuse its saved task result and skip check execution.
Leave shared receipt directories in place during verification so concurrent
workers keep using the same lock.

Only repository checks are shared. Each task still runs its selected acceptance
tests and receives its own independent review and documentation assessment.
Current condition bindings and prerequisites are rechecked through the existing
Matters workflow. Sharing grants no approval or business acceptance. Reuse across
different commits is deliberately unsupported; it would need declared source
inputs for each check rather than a blanket exemption for documentation files.

The person implementing a change supplies any tools, test data and setup
needed to demonstrate it in the affected project. To make a check available
to the independent reviewer, list its command under `review.experiments` in
that project's enrollment. Each entry maps a name to an argument array, for
example `"totals": ["{repo}/.venv/bin/python", "tests/check_totals.py"]`.
The reviewer can run that check in the submitted checkout and cite its output.
When a condition requires an observation the project cannot provide, it stays
unproven. Enroll only repositories whose code and output may be shared with Codex.

`review_failed` means the observed behavior contradicted the Bead.
`review_unproven` means the evidence was insufficient. `review_blocked`
indicates an unavailable reviewer or invalid response. After correcting the
cause, resubmit with `--retry` to repeat just the review if tests already
passed. New work requires submitting its new commit. Repeated hook deliveries
reuse completed test and review receipts. A receipt directory contains the
review assignment, structured verdict and identified observations; interrupted
reviews may need to be repeated.

## Review documentation before closing

Record the starting revision at claim time and pass it with `--base`. The
reviewer sees the whole change, including earlier implementation commits and
docs included by the implementer. When the base is omitted, the verifier can
reuse the Bead's earlier range or use an unambiguous branch point. For an
initial commit it compares with an empty tree. On a shared main branch pass
the base explicitly. Already closed Beads retain their historical results.
Resubmit open submissions from older installations with their original base.

After code approval, a separate read-only reviewer receives the Bead, the
independent observations, the verdict on each condition, and the project's docs.
It records one of three decisions.

1. **No edit needed.** Record the reason and cite existing coverage when it
   applies. If the submission already changed documentation, validate the
   submitted instructions and run the project's documentation checks.
2. **Edit needed.** Identify the reader, their task, and the affected files.
   A writer prepares targeted edits in an isolated copy of the docs repository.
   The verifier runs the project checks, and a fresh reviewer verifies the
   resulting instructions. A successful draft creates a local
   `feature/docs-…` branch in the docs repository. The working tree and the
   accepted branch stay untouched. Different Beads may reuse a draft after
   checking it against their own requirements.
3. **Cannot decide.** Record the missing information and who can resolve it.
   The Bead stays open. After supplying the missing information or fixing
   access, run `matters-beads resume "$id" --retry`. Add `--docs-note "See the
operator guide, section Setup"` to point the reviewer to evidence. A note
cannot override the checks. Changed enrollment
   requires another install and submission. Code changes require a new
   submission.

The workspace enrollment chooses the repository that owns the instructions.
This optional section goes inside a repository entry in `beads-verification.json`.

```json
"documentation": {
  "repo": "../product-manual",
  "paths": ["README.md", "guides"],
  "accept_ref": "refs/remotes/origin/main",
  "guidance": "The setup guide is for operators. Include the minimum supported version.",
  "checks": [["{docs_repo}/.venv/bin/python", "tests/check_examples.py", "{code}"]]
}
```

With no section, review uses the code repository, `README.md` and `docs/`,
and no additional check commands. Set explicit paths for other locations.
A path is a literal file or directory. The default accepted branch is the
first available of `origin/HEAD`, local `main`, and local `master`. Set it
explicitly for projects using another process. A remote-tracking ref reflects
the last fetch in the owning checkout. The verifier does not fetch from a
network, open pull requests, approve its own changes, or publish.

If code and instructions share a repository, set
`"use_matter_branch": true` in `documentation` to accept checked edits on
the [tracked Matter branch](matter-pull-requests.md). It must contain the submitted
code. Apply the checked writer draft to that branch using the project's usual
process, then reconcile. When no such branch is tracked, `accept_ref` still
applies. For another documentation repository, use its own acceptance branch.

Checks run in an isolated copy of the candidate documentation. `{code}` is
an isolated checkout of the exact approved software revision. `{repo}` and
`{docs_repo}` refer to the installed tools in the enrolled repositories.
Implementers supply the project's build, link or executable-example checks
as appropriate. Treat these commands and both repositories as trusted.
The writer can edit ordinary non-executable prose files in the enrolled paths.
MDX can contain executable code and is read-only for the writer. Executable
sources and changes to a generator go through normal implementation
review. A condition about a live deployment still needs deployment evidence.

Use `matters-beads docs-status` to see open decisions and draft branches.
Route a draft through the owning project's ordinary review or merge process.
After acceptance, refresh the configured ref using that project's usual
workflow. Run `matters-beads resume "$id"` or `matters-beads docs-status
--reconcile` to check outstanding drafts. The same checked commit reuses its
validation. A squash or an equivalent maintainer edit is checked against
the accepted contents. A draft by itself cannot close a Bead. Failed checks,
missing evidence, a changed submission or unresolved documentation keep it open.
The local receipt records the code revision, the decision and evidence, and
the accepted documentation revision when an edit was required.

## Return to Matters and recover

`matters-beads pending` lists completed deliveries awaiting condition
verification. It rereads enrolled graphs and includes every condition on the
originating node and its unresolved prerequisites. An unavailable graph or a
changed binding is flagged for review. The verifier never marks a condition
from task closure. An independent verdict of `met` for the Bead can coexist with an unproven
Matter condition. The triage coordinator evaluates per-condition findings against
the current graph, records any
verified changes using the current graph revision, and acknowledges the
review with `matters-beads reviewed "$id" --commit "$sha" --evidence "..."`.

The hook ignores unrelated issues. A later update to the same issue may wake
the worker again. The local receipt includes the commit, acceptance criterion,
test selection, configured checks and graph bindings in its identity. If the
process was interrupted or another blocker has since cleared, run
`matters-beads resume "$id"`. Completed checks are reused. An interruption
before the check result was saved can require repeating the check. For a
recorded failure use a fixed commit, or repeat the same submission with
`--retry` to rerun an intermittent failure. Keep the local
`.beads/matters-verification/` directory on the coordinator host. This pilot
coordinates writers on that host and does not synchronize receipts across clones.
