# Implementation narratives

For migrations, significant refactors, changes spanning several components, or
work with substantial uncertainty, create `<slug>.md` in this directory using
the template below. Link it from the related Bead. Small, straightforward changes
can use their Bead description without a separate narrative.

Write enough context for a fresh agent to understand the approach and resume
without the original conversation. Reference the selected graph and Matter;
read current success conditions from Matters. Keep task status and progress in
Beads. Milestones explain the sequence and observable intermediate results.

Update the narrative when the approach changes and before handoff. Link relevant
learning logs, evidence, and related Beads. Incorporate findings into the current
approach so readers can resume without reconstructing it from log history.

## Template

```markdown
# <Change>

## Related Matter and Beads

Identify the originating graph, Matter, relevant conditions, and Beads.

## Context and orientation

Explain the relevant current behavior, files, interfaces, assumptions, and terms.

## Approach and rationale

Describe the proposed changes, why this approach fits, and important alternatives.

## Milestones and observable results

Explain the sequence, integration points, and verifiable result of each milestone.

## Verification

Give exact commands, working directories, inputs, and expected behavior. Link
acceptance evidence in the related Beads.

## Recovery

Explain safe retries, partial-failure recovery, and rollback where relevant.

## Related decisions and discoveries

Link learning logs and summarize findings that shaped the current approach.
Before final handoff, summarize the result, remaining gaps, and lessons learned.
```
