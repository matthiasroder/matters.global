# Open a draft PR when a Matter is complete

When the graph confirms that the last condition and all prerequisites are met, Matters queues one draft pull request for the owning GitHub repository. The next eligible Matter can start immediately. A slow push, a failed GitHub request or a PR waiting for human review does not delay triage. The worker never merges a PR.

## Set up the owning project

1. Choose a project graph, its owning checkout, and the branch that receives changes. Install Git and an authenticated GitHub CLI (`gh`) on the POSIX host that updates the graph. The checkout needs a matching fetch and push `origin` on github.com, a fetched base branch, and permission to push the Matter branch and open a PR.
2. Enroll the graph once on that host. This authorizes publishing future completed Matter IDs, their condition labels and their branch changes to that repository's audience. Existing completions are left alone.

   ```sh
   matters pr enable --state "$graph" --repo "$repo" --base main
   ```

   If the graph also contains personal work or work owned by another project, add `--only-tracked` at enrollment. Only Matters explicitly assigned to this repository with `track` will publish. Running `matters pr status --state "$graph"` shows the local route. A null route means publication is off.

3. Before starting a Matter, bind its dedicated work branch. Use the printed branch name, or choose one explicitly. Commit its software and documentation there. The command leaves the current checkout and uncommitted files untouched.

   ```sh
   matters pr track improve_search --state "$graph" --branch feature/improve-search
   ```

   Use that branch in the project's usual checkout or worktree. If Matter B needs code from A before A's PR merges, bring A's verified commit into B's branch before building and testing B. Both PRs target the configured base. B may temporarily show inherited changes until A merges. A Matter that needs a *merged* or *deployed* result should have a condition that explicitly verifies that event.

## What happens at completion

1. For linked software Beads, the independent reviewer verifies the work and the documentation reviewer decides whether readers need an update. With `documentation.use_matter_branch` enabled, a checked documentation edit can be accepted on the dedicated Matter branch. The coordinator can then verify the linked condition without waiting for the final PR.
2. The normal graph update records the verified condition. If all conditions and prerequisites now hold, it saves the branch commit and queues delivery on disk. A single mark can resolve several Matters. Each gets its own request. An empty newly created placeholder does not produce a PR.
3. A separate process pushes the selected commit and opens a draft with a checklist of the Matter's conditions. An existing open PR on the same head and base is reused. Its original description is preserved. No other graph data or Beads logs are copied into the PR.
4. Triage refreshes eligibility immediately. A pending PR appears in the run report and stays available for human review. It does not hold a dependency open. Reopening a Matter stops a queued delivery. It does not automatically close an existing PR.

GitHub needs a change to compare. By default, when the branch has no changes left to merge, the PR proposes a short completion note under `docs/matters-completed/`. Only the PR branch receives the note. For a project that wants to skip these PRs, select `--no-changes skip` at enrollment. To change the policy for future work, repeat the same enrollment command with the new setting. Already tracked Matters keep their original policy.

## Check or retry delivery

```sh
matters pr status --state "$graph"
matters pr status improve_search --state "$graph"
matters pr reconcile --state "$graph"
matters pr retry improve_search --state "$graph"
```

Status shows `tracking`, `queued`, `opened` with its URL, `no_changes` for the skip policy, or `failed` with the reason. Reconcile recovers queued requests after an interruption. Fix an access or network failure, then retry. The worker looks for the existing PR first, including after a lost response. A retry preserves the selected commit. If the branch has moved, restore its verified tip or reopen and verify the changed work. A closed, unmerged PR is reported for human attention. The worker never force-pushes.

Enrollment and queued jobs are local to the graph's canonical path and host. Use one coordinating host per graph. After restoring a backup or editing a graph outside the normal Matters commands, run `reconcile` there.
