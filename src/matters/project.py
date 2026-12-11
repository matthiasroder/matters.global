"""Initialize a project for use with the installed Matters CLI."""

import json
import shutil
import subprocess
from pathlib import Path

from .codex_hooks import install_follow_hooks, validate_follow_hooks
from .project_beads import beads_executable, init_beads
from .rules import state_lock, state_lock_path
from .storage import PROJECT_MARKER, PROJECT_STATE, load_state, save_state


STARTER_TEST = '''"""Run from the project root with python3 -m unittest discover -s tests."""

import json
import unittest
from pathlib import Path


class ProjectTest(unittest.TestCase):
    def test_project_graph_is_readable(self):
        graph = Path(__file__).resolve().parents[1] / ".matters" / "matters.json"
        state = json.loads(graph.read_text(encoding="utf-8"))
        self.assertIsInstance(state["matters"], list)
'''


SKILLS = ("matters", "matters-coach", "matters-triage")
PYTEST = ["{python}", "-m", "pytest", "-q"]
MATTERS_GUIDANCE = """## Matters owns outcomes and planning

Start planning by reading the graph selected by `matters state-path`. Pass
`--state <path>` on every command when targeting a specific graph. Matters owns
desired outcomes, resolution conditions, priorities, and prerequisite
relationships. Define and change these through the project-local Matters skills
in `.agents/skills/`, starting with `matters-coach` for outcome planning. Keep
authoritative goals and completion criteria in Matters rather than the README.
Initialization leaves a new graph empty; use Matters to define or select outcomes.

Record material discoveries, failed approaches, experiments, and decisions in
`logs/` according to `logs/README.md`. Include evidence and related work. Update
the current documentation when findings change it, and link the supporting log.
On resumption, read the current documents and relevant linked logs.
"""

CODE_GUIDANCE = """## Implementation, architecture, and verification

These project rules govern implementation tracking, including generic Beads
setup or `bd prime` guidance. Every implementation Bead must identify the
originating graph, Matter, and conditions it advances. Beads owns implementation
tasks, claims, blockers, progress, and acceptance evidence; start outcome planning
in Matters rather than Beads. Keep task status in Beads and outcome truth in
Matters. Repository logs are canonical for durable engineering learnings;
`bd remember` may retain pointers to those logs.

Read `ARCHITECTURE.md` before substantial software changes. Populate its initial
scaffold from inspected code and verified behavior. It describes the current
system; proposed changes belong in implementation narratives until implemented.
For migrations, significant refactors, changes spanning several components, or
work with substantial uncertainty, create `docs/implementation/<slug>.md` using
`docs/implementation/README.md`. Link it from the related Bead and reference the
originating graph and Matter. Maintain the narrative when the approach changes
and before handoff; keep task status in Beads. When a discovery changes the
architecture or approach, update the corresponding document in the same change
and link the log entry.

For a claimed software
Bead linked to a Matter, record the starting commit, implement the change, then
submit the committed work and its acceptance test for verification.

```sh
matters-beads submit "$id" --base "$before_work" --commit "$sha" --test "$acceptance_test"
```

The verifier runs the checks in `beads-verification.json` and reviews the linked
conditions and documentation. Use `matters-beads docs-status --reconcile` and
`matters-beads pending` to see the results.
"""


def create_missing(path, content):
    try:
        stream = path.open("x", encoding="utf-8")
    except FileExistsError:
        return
    try:
        with stream:
            stream.write(content)
    except OSError:
        path.unlink()
        raise


def project_files(root, *, code):
    brief = (
        f"# {root.name}\n\n<Short description of what this project contains.>\n\n"
        "## Outcomes and priorities\n\n"
        "Outcomes, resolution conditions, and prerequisites live in Matters.\n"
        "Run `matters state-path` to confirm the selected graph. Use the Matters\n"
        "coaching skill to define or revise outcomes.\n\n"
        "## Working with this project\n\n"
        + ("<Setup, run, and verification commands.>\n\n" if code else
           "Use the project-local `matters-coach` skill to define outcomes and\n"
           "choose next steps. Run `matters unlock` to inspect actionable outcomes.\n\n")
        + "## Documentation\n\n"
        + ("- [Architecture](ARCHITECTURE.md) — current system structure and constraints\n"
           "- [Implementation narratives](docs/implementation/README.md) — approaches for substantial changes\n"
           if code else "")
        + "- [Learning logs](logs/README.md) — discoveries, experiments, and decisions\n"
    )
    templates = Path(__file__).with_name("project_templates")
    files = {
        root / "README.md": brief,
        root / "logs/README.md": (templates / "logs.md").read_text(encoding="utf-8"),
    }
    skills_dir = root / ".agents/skills"
    bundle = Path(__file__).with_name("project_skills")
    for name in SKILLS:
        skill = bundle / name
        if not (skill / "SKILL.md").is_file():
            raise ValueError(f"Matters installation is missing the bundled {name} skill. Reinstall the CLI.")
        for source in skill.rglob("*"):
            if source.is_file() and source.suffix in (".md", ".yaml", ".py"):
                files[skills_dir / source.relative_to(bundle)] = source.read_text(encoding="utf-8")
    if code:
        verification = {"path": ".", "checks": [PYTEST],
                        "acceptance_check": [*PYTEST, "--junitxml={junit}", "{test}"]}
        files.update({
            root / "ARCHITECTURE.md": (templates / "architecture.md").read_text(encoding="utf-8"),
            root / "docs/implementation/README.md": (templates / "implementation.md").read_text(encoding="utf-8"),
            root / "beads-verification.json": json.dumps({"repositories": {"app": verification}}, indent=2) + "\n",
            root / "src/.gitkeep": "",
            root / "tests/test_starter.py": STARTER_TEST,
            root / ".gitignore": "__pycache__/\n",
            root / ".matters/.gitignore": ".matters.json.lock\n",
        })

    return files


def check_destinations(root, files, links, *, code):
    graph = root / PROJECT_STATE
    directories = {root / ".claude/skills", root / ".codex"}
    regular_files = {*files, graph, root / PROJECT_MARKER, state_lock_path(graph)}
    regular_files.update(root / name for name in (
        ".codex/hooks.json", ".codex/config.toml", ".codex/.gitignore",
        "AGENTS.md", "CLAUDE.md",
    ))
    if code:
        directories.update(root / name for name in (
            ".beads/hooks", ".beads/matters-verification", ".agents/skills/beads/agents",
        ))
        regular_files.update(root / name for name in (
            ".beads.gate.lock", ".beads/metadata.json",
            ".claude/settings.json",
            ".agents/skills/beads/SKILL.md", ".agents/skills/beads/agents/openai.yaml",
        ))
    for path in (*regular_files, *directories):
        directories.update(root / parent for parent in path.relative_to(root).parents)
    for path in directories:
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError(f"Expected a project directory at {path}")
    for path in regular_files:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Expected a regular project file at {path}")
    for path, target in links.items():
        if path.is_symlink() and path.readlink() == target:
            continue
        if (path.exists() or path.is_symlink()) and not (path / "SKILL.md").is_file():
            raise ValueError(f"Expected a Claude skill at {path}")
    validate_follow_hooks(root)


def init_project(directory, *, code):
    root = Path(directory).expanduser().resolve()
    graph = root / PROJECT_STATE
    claude_skills = root / ".claude/skills"
    links = {claude_skills / name: Path("../../.agents/skills") / name for name in SKILLS}
    files = project_files(root, code=code)
    check_destinations(root, files, links, code=code)
    git_dir = root / ".git"
    if code and git_dir.is_symlink():
        raise ValueError(f"Cannot initialize Git through a symlink at {git_dir}")
    if code:
        if not shutil.which("git"):
            raise ValueError("Install Git for a code project or use --no-code.")
        bd = beads_executable()
        if git_dir.exists():
            subprocess.run(
                ["git", "-C", str(root), "--git-dir=.git", "rev-parse", "--git-dir"],
                check=True, stdout=subprocess.DEVNULL,
            )

    # Serialize scaffold runs with graph writes. Publish the project marker
    # last, so discovery only switches to the project after successful setup.
    with state_lock(graph):
        if graph.exists():
            load_state(graph)
        if code and not git_dir.exists():
            subprocess.run(
                ["git", "-C", str(root), "--git-dir=.git", "--work-tree=.", "init", "--quiet"],
                check=True,
            )
        for path, content in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            create_missing(path, content)
        if not graph.exists():
            save_state(set(), {}, set(), path=graph)
        claude_skills.mkdir(parents=True, exist_ok=True)
        for path, target in links.items():
            if not path.exists():
                path.symlink_to(target, target_is_directory=True)
        if code:
            init_beads(root, bd)
        for name in ("AGENTS.md", "CLAUDE.md"):
            path = root / name
            create_missing(path, "")
            with path.open("r+", encoding="utf-8") as instructions:
                existing = instructions.read()
                # Preserve existing guidance, including earlier initializer versions.
                # Existing projects adopt revised sections through a reviewed edit.
                if "## Matters owns outcomes and planning" not in existing:
                    instructions.write("\n\n" + MATTERS_GUIDANCE)
                if code and "## Implementation, architecture, and verification" not in existing:
                    instructions.write("\n\n" + CODE_GUIDANCE)
        install_follow_hooks(root)
        create_missing(root / PROJECT_MARKER, "")
    return root
