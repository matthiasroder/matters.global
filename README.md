# matters.global

`matters.global` contains the reusable matters engine and the first-party agent skill that uses it.

## Core Concepts

A matter is any concern, goal, decision, responsibility, risk, or question worth tracking. Each matter has observable conditions that define what must be true for it to count as resolved.

Dependencies connect matters when one must be resolved before another can be resolved. A dependency `(a, b)` means `a` has to resolve before `b` can resolve.

The engine derives three working views from those primitives:

- `universe`: unresolved matters whose prerequisites are already resolved, so they are actionable now.
- `frontier(root)`: immediately actionable downstream matters unlocked by a resolved root.
- `horizon(root)`: the farthest unresolved descendants visible downstream from a root.

## Example

```json
{
  "schema_version": 2,
  "matters": ["define_offer", "send_proposal"],
  "conditions": {
    "define_offer": [
      { "label": "Scope and price are written down", "truth": true }
    ],
    "send_proposal": [
      { "label": "Proposal has been sent to the client", "truth": false }
    ]
  },
  "dependencies": [["define_offer", "send_proposal"]]
}
```

In this example `send_proposal` is in the universe because its prerequisite is resolved and its own condition is still false.

## Layout

```text
src/matters/          # reusable Python package
skills/matters/        # agent skill instructions
skills/matters-coach/  # coaching skill for goals, planning, and next steps
skills/matters-triage/ # execute eligible work across a graph and defer blockers
examples/             # non-personal example state
scripts/              # repository maintenance scripts
tests/                # engine and storage tests
```

The skills are intentionally thin. Shared behavior belongs in `src/matters`, not in a skill directory.

[skills/matters/SKILL.md](skills/matters/SKILL.md) owns graph persistence, including scoped authorisation for verified completion marks during an execution run. [skills/matters-coach/SKILL.md](skills/matters-coach/SKILL.md) is the coaching layer for goals, planning, progress and reviews. [skills/matters-triage/SKILL.md](skills/matters-triage/SKILL.md) executes eligible work across a selected graph, verifies results, defers individual blockers and records evidence for resumption. It follows the matters skill for every write; reviews and dry runs remain read-only.

## Installing Matters

### 1. Install the command once per computer

On macOS or Linux, install Git and uv. With Homebrew, run `brew install git uv`.
On Debian or Ubuntu, install Git with `sudo apt-get install git` and install uv
with `curl -LsSf https://astral.sh/uv/install.sh | sh`. Other platforms and
package managers are listed in the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

Install the tagged release. The same command upgrades an older Matters installation.

```sh
export PATH="$HOME/.local/bin:$PATH"
uv tool install --python 3.11 'https://github.com/matthiasroder/matters.global/archive/refs/tags/v0.3.0.tar.gz'
uv tool update-shell
export PATH="$(uv tool dir --bin):$PATH"
matters project init --help
```

The package supplies the `matters` and `matters-beads` commands, the three Matters
skills, and the Python dependencies for the starter tests and verifier.

### 2. Initialize the project

Run this from the directory that should contain your project.

```sh
matters project init conference-app
cd conference-app
```

To add the full setup to an existing project, run `matters project init` from its
root. You can also rerun the original command from its parent directory. Init
fills in missing scaffold and skill files, keeps the graph and issue history,
and loads the project's settings from `beads-verification.json` on each run.

| In the project | What init installs |
| --- | --- |
| `.matters/matters.json` | Project graph, selected automatically inside the project |
| `.agents/skills/` | `matters`, `matters-coach`, `matters-triage`, and the Beads skill |
| `.claude/skills/` | Links to the three Matters skills for Claude Code |
| `.beads/` | Beads issue database and executable verification hook |
| `AGENTS.md`, `CLAUDE.md` | Agent instructions for the project, with native Codex and Claude hooks |
| `beads-verification.json` | Repository checks and the command for testing a submitted Bead |
| `.git/`, `README.md`, `src/`, `tests/` | Local Git repository, repository overview, source directory, and starter test |
| `ARCHITECTURE.md` | Unpopulated scaffold for current system structure, constraints, and verified operating commands |
| `docs/implementation/README.md` | Template and instructions for substantial implementation narratives |
| `logs/README.md` | Instructions for recording discoveries, experiments, decisions, and evidence |

Init reuses `bd` on your `PATH`. If it is missing, init downloads the official
Beads 1.3.2 binary for macOS or Linux on arm64 or x86-64, verifies its SHA-256,
and installs it in `~/.local/bin`. For another architecture, install a compatible
`bd` first. [Beads release binaries](https://github.com/gastownhall/beads/releases/tag/v1.3.2)

For a planning project, run `matters project init conference --no-code`. This
installs the repository overview, graph, three Matters skills, `AGENTS.md`,
`CLAUDE.md`, and learning-log instructions. It works without Git or Beads and
omits the software architecture and implementation-narrative scaffolds. Run init
again in code mode to add them later.

A new graph starts empty. Define or select outcomes through Matters and its
coaching skill. The README explains how to work with the project; authoritative
goals, completion criteria, priorities, and prerequisites live in the graph.
Init reports the project graph and the effective selected graph inside the new
directory. `MATTERS_STATE` takes precedence over project discovery, including
relative paths resolved from that directory; unset it to select the project
graph automatically.

For code projects, read `ARCHITECTURE.md` before substantial changes and populate
it from inspected code and verified behavior. Use the narrative template for
migrations, significant refactors, changes spanning several components, or work
with substantial uncertainty. Link each narrative from its Bead and identify
the originating graph and Matter. Keep implementation progress in Beads and
outcome truth in Matters. Record material findings in `logs/` and incorporate
their implications into current documentation in the same change.

### Adopt the guidance in an existing project

Upgrade the Matters package using your usual tagged installation, then rerun
`matters project init` from the project root (or add `--no-code` for a planning
project). Init fills missing scaffolds and appends missing guidance sections
without replacing existing content. It preserves existing READMEs, architecture,
narratives, logs, copied skills, and graph data. A preserved no-code README may
need links to the software documentation after upgrading to code mode.

Review existing `AGENTS.md` and `CLAUDE.md` against the generated guidance and
keep their project policies aligned. Existing sections and copied skills are
not automatically refreshed; review their changes before updating them. Move
authoritative goals and completion criteria from an older README through the
normal Matters workflow, then replace those sections with navigation to the
selected graph. Initialization does not import prose into the graph.

With a Matters build that supports `matters follow --attach`, init configures the
Matters `Stop` and `Interrupt` hooks in both code and no-code projects, preserves
unrelated handlers, and leaves follow mode inactive until you attach or launch a
run. If `.codex/config.toml` explicitly sets `features.hooks` to `false`, init
fails. Enable hooks in that file before retrying. Codex requires review and trust
of new or changed handlers before it runs them.

### 3. Check the installation

Run these in the new code project. The first two commands should point inside
this project. The starter test reads the project graph.

```sh
matters state-path
bd where
bd ready
bd setup codex --check
bd setup claude --check
test -x .beads/hooks/on_update
matters-beads pending
python3 -m unittest discover -s tests
```

Open Codex or Claude Code in the project (restart an existing session to pick up
the new skills). To create a first Matter, run
`matters create 'launch the app (attendees can view the schedule)'`.

The initializer's [implementation narrative](docs/implementation/project-initializer.md)
describes the documentation responsibilities and verification for this setup.
See [ARCHITECTURE.md](ARCHITECTURE.md) for the engine and tool boundaries and
[logs/README.md](logs/README.md) for recording learnings.

### 4. Use the enrolled verifier

Code projects are enrolled during init, including before their first commit.
Commit the project baseline before starting work on a linked Bead. The default
checks run pytest in a disposable checkout of the submitted commit and require
the selected acceptance tests to run and pass. For a different test stack,
edit `beads-verification.json` and run `matters-beads install` from the project root.

Before submitting your first linked Bead, install the Codex CLI (for example
`npm install -g @openai/codex` with npm installed), then run `codex login`
and `codex login status`. An authenticated Codex CLI runs the independent
condition and documentation reviews, including for projects edited in Claude
Code. [Codex CLI installation](https://developers.openai.com/codex/cli/)

After claiming a linked Bead and committing its implementation, submit it with
its acceptance test, replacing the example values with your issue and commits.

```sh
matters-beads submit "$id" --base "$before_work" --commit "$sha" --test tests/test_feature.py
```

See the [Beads verification workflow](docs/beads-verification.md) for target
bindings, review results and documentation acceptance, and the
[local MCP guide](docs/local-mcp.md) to connect an MCP client.

## Local Development

```sh
python -m pip install -e '.[test,providers,mcp]'
python -m pytest
```

With Node.js installed, pytest also runs the browser API and terminal lifecycle
tests. They can be run separately with `node --test tests/web_app.test.cjs`.
Tests isolate Matters model configuration from the developer's user settings.

Core installation does not include provider SDKs. Install `.[openai]`,
`.[anthropic]`, or `.[providers]` for the corresponding API adapters. The
`codex-cli` adapter has no additional Python dependency.

The package installs a `matters` CLI:

```sh
matters create 'go to Mars (human lands and stays on Mars for at least one year) > build spaceship that can fly to Mars > assemble spaceship in earth orbit'
matters universe --state examples/matters.example.json
matters frontier root --state examples/matters.example.json
matters horizon root --state examples/matters.example.json
matters unlock --state examples/matters.example.json
matters extract notes.txt --source-type notes --state examples/matters.example.json
matters tots open_question --context evidence.txt --state examples/matters.example.json
matters export-public --state private.matters.json --visibility visibility.json
matters merge-public --state private.matters.json --public-state public.matters.json --visibility visibility.json
matters web --state examples/matters.example.json
```

## State Files

The graph shipped in this repository, [`.matters/matters.json`](.matters/matters.json), is intentionally empty. Keep personal Matters and other projects’ work in their own graph files.

An explicit `--state` path takes precedence, followed by `MATTERS_STATE`.
Otherwise, from an initialized project or one of its subdirectories, Matters
uses the project's graph. It looks for the nearest `.matters/project` marker,
stopping at the Git repository root. Everywhere else it uses
`~/.local/share/matters/matters.json`. Run `matters state-path` to see which
file a command will use. For an older project, run `matters project init` with
the desired options to adopt its existing graph.

## Creating Matters

`matters create` writes new matters to the selected state file. The compact
form is:

```sh
matters create 'goal matter (observable resolution condition) > prerequisite matter > earlier prerequisite'
```

The chain reads left-to-right as "depends on", while saved dependency edges use
the engine direction `prerequisite -> dependent`. For example:

```sh
matters create 'go to Mars (human lands and stays on Mars for at least one year) > build spaceship that can fly to Mars > assemble spaceship in earth orbit'
```

creates:

```text
assemble_spaceship_in_earth_orbit -> build_spaceship_that_can_fly_to_mars -> go_to_mars
```

Parentheses at the end of a segment define that matter's first false condition.
Segments without parentheses get a default condition of `Resolved: <matter>`.
Because `>` is shell redirection when unquoted, quote the expression or pipe it:

```sh
printf '%s\n' 'go to Mars (human lands and stays on Mars for at least one year) > build spaceship that can fly to Mars' | matters create
```

## Unlock Reports

`matters unlock` scans the unresolved tree, finds currently actionable matters, and proposes concrete next actions for each false condition. Actions are marked as either `agent_can_start` or `needs_human_input`.

The text format is meant for a quick agent planning pass:

```sh
matters unlock --state ~/.local/share/matters/matters.json
```

Use JSON output when another tool should consume the report:

```sh
matters unlock --json --state ~/.local/share/matters/matters.json
```

`unlock --json` and `show <matter> --json` include a `revision` identifying the
whole graph snapshot used for that result. `unlock.items` describes actionable
matters; `unlock.blocked` contains blocked matter IDs. Use `show` to inspect
their conditions and prerequisites too. When combining reads, refresh if their
revisions differ.

After verifying a condition, protect its update with the revision from the
reviewed snapshot:

```sh
matters show ship_first_version --json --state project.json
matters mark ship_first_version 1 true --state project.json --expected-revision <revision>
```

Replace `<revision>` with the returned token. The check happens inside the
graph-write lock; a conflict leaves the state unchanged. Read and reassess the
condition and its context before retrying. Existing marks without the optional
flag retain their behavior. CLI condition numbers start at 1; the `index` in
`show --json` starts at 0.

### Follow a matter in Codex

Execution triage always uses follow mode so a normal end-of-turn response does
not end the work. Read-only graph reviews and planning do not start an execution
loop. In an existing Codex chat, attach to that chat from its workspace:

```sh
matters follow ship_first_version --state project.json --attach
matters follow --status
```

The target scope includes its transitive prerequisites. For an explicitly
requested whole-graph run, use `matters follow --all --state project.json --attach`.
Attachment uses `CODEX_THREAD_ID` or `CODEX_SESSION_ID`. If neither is set,
use the current chat's ID for attachment and pass the same ID when checking or
stopping the run.

```sh
matters follow ship_first_version --state project.json --attach --session-id <id>
matters follow --status --session-id <id>
matters follow --detach --session-id <id>
```

If you select the hook-owning workspace with `--directory <workspace>`, use the
same directory for attachment, status, and detach. Check that status shows an
active run with the intended graph and scope before execution.

Attachment merges the Matters `Stop` and `Interrupt` handlers with existing
project hooks and keeps per-session state under `.codex/matters-follow/`.
Review and trust new or changed handlers in Codex with `/hooks` or the desktop
hook-review UI. Installation and passing CLI/hook protocol tests do not prove
that Codex has trusted and executed a hook in the current chat. Missing attachment
or hook readiness is a setup blocker; execution triage does not fall back to an
unprotected direct run.

At the end of a turn, the hook reads the graph and considers the target and its
prerequisites, or the selected whole graph. It keeps looking for executable work
and useful preparation on blocked Matters. Several turns of implementation may
be needed before a condition can become true; the absence of a newly verified
condition does not stop the loop. Human/external labels help prioritize the
remaining work and do not themselves prove that all preparation is exhausted.

When progress genuinely needs human input, an external event or missing access,
Codex explains the exact blocker and ends with `[MATTERS_WAITING]` on its own
line. The first report triggers one continuation to audit all remaining scope,
including preparation on blocked Matters. A repeated genuine wait for unchanged
scope may then yield. The hook checks the graph and the wait protocol; the agent
still has to assess what useful work is possible and stay within its authority.

The hook reads the graph. Codex records verified conditions through `matters mark`
within the authority you gave it. Follow mode has no default continuation cap;
use `--max-continuations <n>` for an explicit limit. It yields when the scope is
resolved, the audited wait is genuine, the explicit limit is reached or the user
stops or pauses. The `Stop` hook also deactivates the run with status
`scope_changed` if the set of Matters in scope changes. Check the revised scope
against the user's authorization and obtain approval for any work outside it.
Then reattach within the authorized scope and verify status before resuming.

To stop the current run, use `matters follow --detach`, adding the same explicit
`--session-id` and `--directory` used for attachment when applicable.

The `Interrupt` hook also deactivates the loop. An agent must detach immediately
when asked to stop or pause. Outside Codex, `matters follow ship_first_version
--state project.json` launches a CLI session; `--launch` requests that explicitly.
Agents attach to the current chat and preserve its constraints instead of
implicitly starting another chat.

## Matter sources

To link a matter to its evidence, put a source file next to the graph. Replace
the graph's last extension with `.sources.json`, so `project.json` reads from
`project.sources.json`. Each matter ID maps to a list of citations.

```json
{
  "schema_version": 1,
  "matter_sources": {
    "ship_first_version": [
      {
        "title": "Pilot evaluation",
        "authors": ["Alex Rivera"],
        "url": "https://example.org/pilot.pdf",
        "pdf_pages": [[2, 2], [5, 7]]
      }
    ]
  }
}
```

`title` and `url` are required. `authors` and `pdf_pages` are optional.
Each page range is inclusive and counts from the first page of the linked PDF.
Use the same number twice for a single page.

```sh
matters show ship_first_version --sources --state project.json
matters show ship_first_version --sources --json --state project.json
```

The JSON form adds a `sources` array, empty when the file or matter entry is
missing. The graph revision describes the graph snapshot. Update citations in
the source file.

## Agent-driven triage

The [triage skill](skills/matters-triage/SKILL.md) works through eligible conditions
in the selected graph. It verifies each outcome and records completion with
`mark --expected-revision`. Codex execution triage always activates
[`matters follow`](#follow-a-matter-in-codex) in the current chat and keeps working
across turns while useful authorised work remains. Reviews and planning remain
read-only.

For projects that track execution in Beads, the skill also supports
[linked tasks and recovery](skills/matters-triage/references/beads-workflow.md).
The local POSIX coordinator lock lets one agent own planning and graph updates
while workers handle independent tasks. A closed task prompts verification
against the current Matters condition.

Participating software workspaces can [install the Beads verification hook](docs/beads-verification.md).
It runs the repository and acceptance tests, asks an independent Codex reviewer
to verify the submitted behavior, and returns a separate evidence-based verdict
for each linked Matters condition. After code approval, a documentation reviewer checks what readers need. If the
existing docs cover the change, it records why. If an edit is needed, a writer
prepares it in the owning project. The Bead stays open until that project accepts
the checked edit. The reviewer never publishes a website.

A project can also [open a draft PR for each completed Matter](docs/matter-pull-requests.md).
The final verified condition queues the PR once its prerequisites are complete.
Triage can start the next eligible Matter while GitHub handles the request.

## Browser Graph UI

Run a local web UI to inspect and edit the real matters graph in a browser:

```sh
matters web --state examples/matters.example.json
```

The default **3D cloud** uses 3d-force-graph 1.80.0 to place matters in stable
topic neighborhoods. Drag to orbit, scroll to zoom, and right-drag to pan.
Click a neighborhood to approach it, or select a matter to frame its dependency
context and inspect its conditions. Search and status filters dim nonmatches
without moving nodes. Labels become visible as you approach; selected and
connected matters receive priority when labels would overlap.

Neighborhoods are inferred from recurring words in matter IDs and nearby
dependencies. They are display groupings, not new dependency edges. Positions,
topic assignments, and the camera are stored per graph in the browser's local
storage. Existing positions survive condition changes and new matters. Clearing
browser storage discards this display state; the source Matters file is never
changed by arranging or navigating the cloud. If browser storage is unavailable,
the scene still works with deterministic positions for the current graph.

**2D focus** uses Cytoscape and Dagre for a directed dependency diagram. Arrows
point from prerequisites to dependents. **Open 2D focus** in the inspector
shows the selected matter's dependency context; **Back to overview** restores
the cloud camera and selection. The 2D scope menu offers Attention, Universe,
and All graph. Both views support condition updates and graph editing.

If WebGL or the cloud module cannot load, the existing canvas Overview remains
available. It uses the deterministic goal-centered solar-system layout. The
standalone `matters view` command continues to use that canvas renderer.
Pass `--no-open` to write the HTML without launching a browser, and `--png`
to also write an image a chat client can attach.

The top toolbar and the chat-style command panel both expose common graph
operations:

```text
universe
unlock
frontier <matter_id>
horizon <matter_id>
create goal matter (observable condition) > prerequisite matter
extract source text to inspect
```

The command panel is local and engine-backed in this first version. It does not
launch or control Codex, Claude, or other agents directly yet; those integrations
can be added through a future adapter layer.

### Terminal and access control

The browser UI includes a terminal. The **Terminal** button in the toolbar opens
a real interactive shell (`$SHELL`, or `/bin/sh`) running on the machine that
started `matters web`, as the user who started it, in the state file's directory
by default. Anything typed there runs with your privileges: the UI is an agent
cockpit, not only a graph viewer.

Two things keep that shell where it belongs:

- **Loopback only by default.** `matters web` binds `127.0.0.1`, so only this
  machine can reach it.
- **A per-run API token.** The server mints a random token at startup and every
  `/api/` request must present it. The token appears only in the launch URL that
  `matters web` prints and opens, is never written to disk, and changes on every
  restart. Open that URL — a browser pointed at the bare address will load the
  page but get `401` on every API call. The page keeps the token in memory and
  removes it from the address bar, so copying the URL out of the browser after
  it loads does not share it. Sharing the printed launch URL does.

`--allow-remote-access` is required before `--host` will accept a non-loopback
address. Without it, a non-loopback `--host` is refused. With it, the graph UI
and the shell become reachable from every host that can reach that address, and
`matters web` prints a warning saying so. Only pass it on a network you control,
and remember the launch URL is then a credential for code execution on this
machine.

Terminal input is queued in order with a 1 MiB limit; an input request either
accepts the complete chunk or reports that the buffer is full. Exited sessions
close their processes and PTYs immediately, retaining final output for one
minute. A session without a browser heartbeat for one hour is closed. Hiding
the terminal keeps a slower heartbeat, so it does not terminate running work.

Wildcard binds also require the remote-access flag:

```sh
matters web --host 0.0.0.0 --allow-remote-access --state project.matters.json
```

On another machine, replace `127.0.0.1` in the printed launch URL with this
server's LAN IP, preserving the port and token. The API accepts the concrete
destination IP of the connection and still checks the token and request origin.

Graph edits carry the identity of the graph displayed in the browser. If another
tab switches the active graph, stale edits are rejected; use **Switch graph** to
select the intended file again. API clients must send the `graph_id` returned by
`GET /api/state` as the `X-Matters-Graph` header on matter, condition, dependency,
and command requests. They must also send the returned `revision` as
`X-Matters-Revision`. Writes compare that revision inside the file transaction,
so a CLI edit or another tab cannot silently change which condition a positional
edit addresses. Missing or stale preconditions return HTTP 409 without applying
the edit. The browser offers **Refresh graph** so the user can review and retry.
Condition truth values in API writes must be JSON booleans.

## Python reconciliation API

`reconcile_candidates` requires the existing dependency graph as a keyword
argument, including an explicit empty set for a graph without edges:

```python
matters, conditions, id_map, new_edges, flips = reconcile_candidates(
    candidates, matters, conditions, store, embedder,
    dependencies=dependencies,
)
dependencies |= set(new_edges)
```

It rejects an already cyclic input graph and skips relationships that would
create a cycle, including any condition changes attached to those relationships.
Each accepted edge is included when validating subsequent candidates. The public
`matters.has_dependency_cycle` helper now uses the same iterative graph engine;
its implementation lives in `matters.graph_index`.

## Extraction Proposals

`matters extract` turns source text into candidate matters and dependency candidates. It always prints a proposal and does not save anything to the state file.

```sh
matters extract notes.txt --source-type notes --state ~/.local/share/matters/matters.json
```

Use `-` to read from stdin:

```sh
pbpaste | matters extract - --source-type conversation
```

Every proposal includes candidate matter ids, names, descriptions, resolution
conditions, dependency candidates against existing matters,
`requires_confirmation: true`, and an `engine` field naming which extractor
produced it. LLM-engine candidates also carry a resolution `status`
(`resolved` or `open`) and a truth value per condition; marker-engine
candidates are always unresolved.

### Model provider configuration

Semantic generation is selected explicitly through named profiles in a TOML
file. Matters checks `--config`, then `MATTERS_CONFIG`, then the platform user
configuration directory shown by `matters config path`. It never auto-loads a
repository-local file or activates a provider merely because an API key exists.

```toml
[llm]
default_profile = "personal"

[llm.profiles.personal]
provider = "codex-cli"
model = "gpt-5.6-sol"
auth = "chatgpt"
timeout_seconds = 300

[llm.profiles.openai]
provider = "openai-api"
model = "gpt-5.6"
api_key_env = "OPENAI_API_KEY"

[llm.profiles.claude]
provider = "anthropic-api"
model = "claude-sonnet-4-6"
api_key_env = "ANTHROPIC_API_KEY"

[llm.workflows.extraction]
profile = "personal"
on_unavailable = "marker"

[llm.workflows.reconciliation]
profile = "personal"
on_unavailable = "skip"

[llm.workflows.tots]
profile = "personal"
on_unavailable = "error"
```

Configuration stores only environment-variable names, never credential values.
For subscription-backed Codex use, run `codex login` with ChatGPT. Inspect the
resolved path and provider readiness without making a model request:

```sh
matters config path
matters config check
matters config check --profile personal
```

For a new Codex/ChatGPT installation, create the user configuration without
putting credentials in it:

```sh
codex login
CONFIG_PATH="$(matters config path)"
mkdir -p "$(dirname "$CONFIG_PATH")"
"${EDITOR:-vi}" "$CONFIG_PATH"
```

Use the `personal` Codex profile and workflow sections from the TOML example
above, then run `matters config check --profile personal`. The check verifies
the saved ChatGPT authentication and the isolated Codex command without making
a model request.

The Codex adapter and its fail-closed capability denylist are tested with Codex
CLI 0.145. After upgrading Codex, run `matters config check` and the provider
tests before relying on live generation; new tool-bearing capabilities may need
to be added to the denylist.

Use `--llm-profile` to select another profile and `--model` for a one-run model
override. `MATTERS_EXTRACT_MODEL` and `MATTERS_TOTS_MODEL` remain model-only
overrides; they do not select a provider.

### Two extraction engines

- **LLM engine** (when an extraction profile is configured): reads prose — paper
  abstracts, sections, blog posts — and extracts the source's actual claims,
  contributions, findings, and open questions as matters. Each matter is judged
  **status-aware**: settled results come back `resolved` (their conditions
  marked true), while gaps, unmet goals, and open questions come back `open`
  (at least one condition false) — so a graph captures both what a field has
  established and what it leaves open. Conditions are evidence-grounded and
  dependency candidates are semantic. This is the right engine for scientific
  papers, which rarely contain explicit markers. It can use Codex with ChatGPT
  authentication, the OpenAI Responses API, or the Anthropic Messages API.
- **Marker engine** (deterministic fallback): recognizes explicit markers like
  `Goal:`, `Problem:`, `Decision:`, `Risk:`, `Responsibility:`, and `Matter:`,
  plus speaker-prefixed lines such as `Agent: Goal: Map creativity
  interventions`. It runs with no network access and no key.

`matters extract` uses the selected extraction profile and falls back to the
marker engine when no profile is configured or the configured provider is
unavailable (the proposal then carries `engine: "marker"` and, after a provider
failure, a redacted `fallback_reason`). Pass `--no-llm` to force marker mode.

```sh
matters extract paper.txt --source-type paper --llm-profile personal
matters extract notes.txt --no-llm   # deterministic, offline
```

For PDFs and documents, extract the readable text first (v1 is text-only), then
pipe it in. See `examples/creativity_research/` for a small corpus and expected
extraction-quality notes.

## Matters ToTs

`matters tots` performs a bounded Tree-of-Thoughts exploration for one
unresolved matter. It uses the target's false conditions, prerequisite context,
direct dependents, and optional evidence text to generate structured hypotheses,
reflect on their grounding and testability, compare them, and expand promising
but distinct directions.

```sh
matters tots open_question \
  --state ~/.local/share/matters/matters.json \
  --context evidence.txt
```

The default search generates four initial candidates, expands to at most eight
nodes over two levels, and permits at most 24 ordered comparisons. Override the
bounds with `--breadth`, `--depth`, `--max-candidates`, and
`--max-comparisons`. Use `--llm-profile` to select a configured provider and
`--model` or `MATTERS_TOTS_MODEL` to override that profile's model. ToTs fails
explicitly when no semantic provider is configured or ready; it never
substitutes a non-semantic fallback.

Start with a bounded live smoke test on a real unresolved matter:

```sh
matters config check --profile personal
matters tots MATTER_ID \
  --state /path/to/matters.json \
  --llm-profile personal \
  --breadth 2 \
  --depth 1 \
  --max-candidates 2 \
  --max-comparisons 2 \
  > matters-tots-smoke.json
```

When both candidates remain viable, this smoke configuration currently makes
four structured model calls: one generation, one batched reflection, one proximity
clustering, and one batch of pairwise judgments in both presentation orders. The
default search can make substantially more calls because it adds candidates,
expansion rounds, and ordered comparisons. `config check` is non-generating;
`tots` is a live provider operation and may consume subscription or API quota.

Each candidate includes its hypothesis, mechanism, assumptions, discriminating
predictions, evidence references, and a falsification-oriented next test.
Graph and context references are validated before evaluation. Candidates are
judged pairwise in both presentation orders; contradictory order judgments
become ties, and the outcomes are aggregated with a tie-aware
Bradley-Terry-Davidson model. Diverse proximity clusters are preserved among the
finalists. External evaluator failures, when supplied through the library API,
exclude candidates before the model tournament. Evaluator results may also set
an explicit `promote`, `neutral`, or `demote` preference; that preference is
applied before the model tournament rank and remains visible in the output.

The JSON output always carries `requires_confirmation: true`,
`state_modified: false`, and
`ranking_semantics: "search_priority_not_truth"`. A high rank means that a
branch appears useful to investigate next. It is not evidence that the
hypothesis is true. The command never changes the selected state file or adds
its candidates to the graph.

## Matter Identity and Reconciliation

When matters from many sources are merged into one graph (for example, extracting
across a whole corpus of papers), matters.global recognizes when a new matter is
the *same* as an existing one by **meaning**, not just by a matching slug — and
lets later evidence resolve earlier open matters. This is a reusable library
layer (`src/matters/identity.py`), used by ingestion pipelines rather than the
`matters extract` CLI.

- **Embedding identity.** Each matter is embedded with a local `model2vec`
  model by default (no API key; a small model downloads on first use; override
  with `MATTERS_EMBED_MODEL`). Candidates are matched by cosine similarity over
  a persisted `.npz` sidecar store kept next to the state file, so reworded
  duplicates collapse into one matter instead of piling up.
- **Relationship-aware reconciliation.** For each new matter and its nearest
  existing neighbours, an LLM classifies the relationship as one of: **same**
  (merge the duplicate), **resolves** (the new matter satisfies an existing
  *open* matter's conditions, so those conditions flip to true — cross-source
  resolution), **link** (complementary, e.g. a problem and its solution — add a
  directed dependency edge), or **distinct**.
- **Role/status guard.** A deterministic check never merges a `resolved` matter
  with an `open` one, a problem with its solution, or a method with a finding
  that uses it — regardless of what the classifier proposes.
- Without an embedding backend or configured reconciliation provider, identity
  degrades safely to slug matching, and reconciliation merges only on very high
  similarity.

Reusable APIs: `get_embedder`, `EmbeddingStore`, `match_candidate`,
`ingest_candidates`, and `reconcile_candidates`.

Embedding sidecars record the embedding model identity and vector dimensions.
Matching rejects incompatible models and populated legacy sidecars without this
metadata. Rebuild explicitly from stored texts with `store.rebuild(embedder)`,
then `store.save()`, before matching again. Custom embedders can expose a
JSON-serializable `cache_identity` containing their model and revision.

## Public Sharing

The first multi-user sharing layer is documented in [docs/multi-user.md](docs/multi-user.md). A private state can be exported into a world-readable public state with a visibility map:

```json
{
  "publish_matters_global_system": "public",
  "resolve_car_insurance_issue": "private"
}
```

```sh
matters export-public --state ~/.local/share/matters/matters.json --visibility visibility.json
matters merge-public --state ~/.local/share/matters/matters.json --public-state public.matters.json --visibility visibility.json
```

The export includes only matters marked `public`, their conditions, and dependency edges where both endpoints are public. The merge path accepts edits to public matters and rejects incoming matter ids that are not marked public.

## Walkthrough

See [docs/walkthrough.md](docs/walkthrough.md) for a small end-to-end example covering `universe`, `unlock`, `extract`, `export-public`, and `merge-public`.
