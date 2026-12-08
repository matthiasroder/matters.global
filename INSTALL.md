# Install Matters

Open Codex or Claude Code in the workspace where you want to use Matters and paste the request below.

> Install Matters for me by following https://github.com/matthiasroder/matters.global/blob/main/INSTALL.md

## 1. Install the command on this computer

On macOS or Linux, install the released CLI with uv. You can reuse this installation across workspaces. If the machine needs uv, follow the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv tool install --python 3.11 'https://github.com/matthiasroder/matters.global/archive/refs/tags/v0.2.0.tar.gz'
```

If uv reports that its executable directory is missing from `PATH`, run `uv tool update-shell` for future sessions. In the current shell, run `export PATH="$(uv tool dir --bin):$PATH"`.

## 2. Add the skills to this workspace

Run this from the workspace root. It uses [Node.js](https://nodejs.org/en/download) 22.20 or newer with `npx`. Choose the agent that opened the workspace. For Claude Code, replace `--agent codex` with `--agent claude-code`.

```sh
npx --yes skills@1.10.1 add matthiasroder/matters.global@v0.2.0 \
  --skill matters --skill matters-coach --agent codex -y
```

The `matters` skill manages the graph, and `matters-coach` helps turn a goal into a next step. The workspace’s `skills-lock.json` records the release for both.

## 3. Verify the installation

Run these checks in the same workspace, using the same agent name as in step 2.

```sh
matters --help
npx --yes skills@1.10.1 list --agent codex
```

The first command should show the Matters commands. The second should list both `matters` and `matters-coach`. If the current agent session hasn’t picked up the skills, reopen it in this workspace. To get started, ask “Help me turn my first goal into a Matters graph.”

## 4. Start a project

Run `matters project init conference-app` to create a code project with Git,
a source folder, and a starter test. For a general project, run
`matters project init conference --no-code`. Enter the new directory to work
with its graph. To use the workspace you already opened, omit the directory name.
