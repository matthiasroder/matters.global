# Verify a Bead before closing it

Install once in each Beads workspace that should use this workflow. A central
workspace can track several code repositories. A repository that only supplies
code needs its usual tests and no Beads hook. The pilot configuration in
[`beads-verification.json`](../beads-verification.json) uses the existing
Matters test suite.

## Enroll a workspace

1. Install this version of the `matters-global` package and Beads 1.3.2.
   The package supplies the `matters-beads` command. Use a POSIX host.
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

Commands are argument arrays. Each runs in a disposable local clone at the
submitted commit, with a temporary home and a limited environment. `{repo}`
refers to the enrolled source checkout, for tools such as its virtualenv.
Test code and input files should come from the disposable checkout. A check
that produces JUnit XML can use `{junit}` as its report path. The pilot uses
this to reject empty and skipped acceptance tests. Enroll
only trusted local projects and commits. This runs code as the current OS
user and provides no security sandbox for third-party pull requests.

## Submit and verify

1. Claim the Bead. Give it an observable acceptance criterion and its original
   [Matters condition bindings](../skills/matters-triage/references/beads-workflow.md#task-metadata).
2. Commit the work in its code repository. Choose tests that establish the
   whole Bead criterion. If the criterion requires external evidence, retain
   the existing evidence-based triage path. A passing code test cannot
   establish an external event.
3. From the Beads workspace, submit the commit and one or more test selectors.

```sh
matters-beads submit "$id" --repo app --commit "$sha" \
  --test tests/test_checkout.py::test_receipt_after_payment
```

For one enrolled repository, `--repo` is optional. `--commit` defaults to its
HEAD. The submit command records the binding, creates or reuses the gate, and
sets the status. The hook wakes a verifier. The submit command also waits for
the result, so a missed hook during submission cannot lose the job. A bare
status change on an unregistered issue does not enroll it.

The shared verifier runs the repository checks and the selected Bead tests.
Duplicate updates to a submission reuse its receipt. A failure leaves the
Bead and gate open. On success, the verifier records the evidence, then closes
the gate and Bead in one transaction. Other live blockers or open children
still prevent closure. A Beads operator with override authority can bypass a gate.

## Return to Matters and recover

`matters-beads pending` lists completed deliveries awaiting condition
verification. It rereads enrolled graphs and includes every condition on the
originating node and its unresolved prerequisites. An unavailable graph or a
changed binding is flagged for review. The verifier never marks a condition
from task closure. The triage coordinator evaluates the evidence, records any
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
