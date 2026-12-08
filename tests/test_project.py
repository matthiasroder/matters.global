import subprocess
import sys

import pytest

from matters.cli import main
from matters.storage import DEFAULT_STATE_PATH, resolve_state_path


def test_init_code_project_and_work_in_subdirectory(tmp_path, monkeypatch, capsys):
    root = tmp_path / "conference app"
    monkeypatch.delenv("MATTERS_STATE", raising=False)
    assert main(["project", "init", str(root)]) == 0
    assert (root / "src").is_dir()
    assert "Goal" in (root / "README.md").read_text()
    assert subprocess.check_output(
        ["git", "-C", root, "rev-parse", "--show-toplevel"], text=True
    ).strip() == str(root)
    assert subprocess.check_output(["git", "-C", root, "remote"]) == b""
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=root, check=True)

    monkeypatch.chdir(root / "src")
    assert main(["create", "Publish schedule (attendees can view it)"]) == 0
    capsys.readouterr()
    assert main(["state-path"]) == 0
    assert capsys.readouterr().out.strip() == str(root / ".matters/matters.json")
    assert main(["list"]) == 0
    assert capsys.readouterr().out.strip() == "publish_schedule"


def test_no_code_works_without_git_and_preserves_existing_work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    alternate = tmp_path / "personal.json"
    monkeypatch.setenv("MATTERS_STATE", str(alternate))
    monkeypatch.setenv("PATH", "")
    graph = tmp_path / ".matters/matters.json"
    assert main(["init", "--state", str(graph)]) == 0
    assert main(["create", "Reserve venue", "--state", str(graph)]) == 0
    original = graph.read_bytes()
    (tmp_path / "README.md").write_text("Conference plan")

    for _ in range(2):
        assert main(["project", "init", "--no-code"]) == 0
    assert (tmp_path / "README.md").read_text() == "Conference plan"
    assert graph.read_bytes() == original
    assert all(not (tmp_path / name).exists() for name in (".git", "src", "tests"))
    assert resolve_state_path() == alternate
    assert resolve_state_path(graph) == graph
    assert not alternate.exists()
    monkeypatch.delenv("MATTERS_STATE")
    assert resolve_state_path() == graph


def test_init_preserves_existing_git_and_tests(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", tmp_path, "remote", "add", "origin", "example"], check=True)
    (tmp_path / "tests").mkdir()
    starter = tmp_path / "tests/test_starter.py"
    starter.write_text("# existing test suite")
    for _ in range(2):
        assert main(["project", "init", str(tmp_path)]) == 0
    assert starter.read_text() == "# existing test suite"
    assert subprocess.check_output(["git", "-C", tmp_path, "remote", "get-url", "origin"]).strip() == b"example"


def test_nested_project_and_repository_boundaries(tmp_path, monkeypatch):
    monkeypatch.delenv("MATTERS_STATE", raising=False)
    assert main(["project", "init", str(tmp_path), "--no-code"]) == 0
    child = tmp_path / "child"
    subprocess.run(["git", "init", "-q", str(child)], check=True)
    assert resolve_state_path(cwd=child) == DEFAULT_STATE_PATH
    assert main(["project", "init", str(child), "--no-code"]) == 0
    assert resolve_state_path(cwd=child) == child / ".matters/matters.json"


def test_init_rejects_conflict_before_creating_scaffold(tmp_path, capsys):
    outside = tmp_path / "existing-data"
    outside.mkdir()
    (tmp_path / "tests").symlink_to(outside, target_is_directory=True)
    with pytest.raises(SystemExit):
        main(["project", "init", str(tmp_path)])
    assert "tests" in capsys.readouterr().err
    assert not (tmp_path / "README.md").exists()
    assert not (tmp_path / ".matters").exists()
    assert not list(outside.iterdir())
    assert not (tmp_path / ".git").exists()


def test_missing_git_can_retry_as_general_project(tmp_path, monkeypatch, capsys):
    root = tmp_path / "new"
    monkeypatch.setenv("PATH", "")
    with pytest.raises(SystemExit):
        main(["project", "init", str(root)])
    assert "--no-code" in capsys.readouterr().err
    assert not root.exists()
    assert main(["project", "init", str(root), "--no-code"]) == 0
