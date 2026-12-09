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
AGENT_GUIDANCE = """## Matters and Beads

Use the project-local Matters skills in `.agents/skills/` for the graph selected
by `matters state-path`. Track implementation in Beads. For a claimed software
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
        f"# {root.name}\n\n## Goal\n\nWhat should this project achieve?\n\n"
        "## Completion criteria\n\nHow will you know the project is complete?\n"
    )
    files = {root / "README.md": brief}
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
    ))
    if code:
        directories.update(root / name for name in (
            ".beads/hooks", ".beads/matters-verification", ".agents/skills/beads/agents",
        ))
        regular_files.update(root / name for name in (
            "AGENTS.md", "CLAUDE.md", ".beads.gate.lock", ".beads/metadata.json",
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
                with (root / name).open("r+", encoding="utf-8") as instructions:
                    if "matters-beads submit" not in instructions.read():
                        instructions.write("\n\n" + AGENT_GUIDANCE)
        install_follow_hooks(root)
        create_missing(root / PROJECT_MARKER, "")
    return root
