"""Initialize a project for use with the installed Matters CLI."""

import shutil
import subprocess
from pathlib import Path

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


def init_project(directory, *, code):
    root = Path(directory).expanduser().resolve()
    graph = root / PROJECT_STATE
    marker = root / PROJECT_MARKER
    brief = (
        f"# {root.name}\n\n## Goal\n\nWhat should this project achieve?\n\n"
        "## Completion criteria\n\nHow will you know the project is complete?\n"
    )
    files = {root / "README.md": brief}
    if code:
        files.update({
            root / "src/.gitkeep": "",
            root / "tests/test_starter.py": STARTER_TEST,
            root / ".gitignore": "__pycache__/\n",
            graph.parent / ".gitignore": ".matters.json.lock\n",
        })

    # Check every destination before making changes to an existing project.
    directories = {root, graph.parent, *(file.parent for file in files)}
    for path in directories:
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError(f"Expected a project directory at {path}")
    for path in (*files, graph, marker, state_lock_path(graph)):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Expected a regular project file at {path}")
    git_dir = root / ".git"
    if code and git_dir.is_symlink():
        raise ValueError(f"Cannot initialize Git through a symlink at {git_dir}")
    if code:
        if not shutil.which("git"):
            raise ValueError("Install Git for a code project or use --no-code.")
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
            path.parent.mkdir(exist_ok=True)
            create_missing(path, content)
        if not graph.exists():
            save_state(set(), {}, set(), path=graph)
        create_missing(marker, "")
    return root
