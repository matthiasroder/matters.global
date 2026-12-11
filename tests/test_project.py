import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile

import pytest

from matters.cli import main
from matters import beads_verify, project_beads
from matters.storage import DEFAULT_STATE_PATH, resolve_state_path


@pytest.fixture
def local_bd(tmp_path, monkeypatch):
    if not shutil.which("bd"):
        pytest.skip("integration test requires installed Beads")
    for key in list(os.environ):
        if key.startswith(("BD_", "BEADS_", "DOLT_", "GIT_")):
            monkeypatch.delenv(key)
    home = tmp_path / "home"
    home.mkdir()
    for key, path in {"HOME": home, "CODEX_HOME": home / ".codex", "XDG_DATA_HOME": home / "data",
                      "XDG_CONFIG_HOME": home / "config", "XDG_CACHE_HOME": home / "cache"}.items():
        monkeypatch.setenv(key, str(path))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def test_init_code_project_and_work_in_subdirectory(tmp_path, monkeypatch, capsys, local_bd):
    root = tmp_path / "conference app"
    monkeypatch.delenv("MATTERS_STATE", raising=False)
    assert main(["project", "init", str(root)]) == 0
    for name in ("matters", "matters-coach", "matters-triage", "beads"):
        assert (root / ".agents/skills" / name / "SKILL.md").is_file()
    skill = root / ".claude/skills/matters-triage"
    assert (skill / "references/beads-workflow.md").is_file()
    subprocess.run([sys.executable, skill / "scripts/coordinator_lock.py", "--help"], check=True)
    assert os.access(root / ".beads/hooks/on_update", os.X_OK)
    codex_hooks = json.loads((root / ".codex/hooks.json").read_text())["hooks"]
    assert {"Stop", "Interrupt", "SessionStart"} <= set(codex_hooks)
    assert "matters-follow/" in (root / ".codex/.gitignore").read_text().splitlines()
    assert json.loads(subprocess.check_output(["bd", "where", "--json"], cwd=root))["path"] == str(root / ".beads")
    enrolled = json.loads((root / ".beads/matters-verification/config.json").read_text())
    assert enrolled["graphs"] == [str(root / ".matters/matters.json")]
    assert enrolled["repositories"]["app"]["documentation"]["accept_ref"] == subprocess.check_output(
        ["git", "-C", root, "symbolic-ref", "HEAD"], text=True).strip()
    assert (root / "src").is_dir()
    readme = (root / "README.md").read_text()
    assert "matters state-path" in readme
    assert "## Goal" not in readme and "## Completion criteria" not in readme
    assert "ARCHITECTURE.md" in readme
    assert "unpopulated scaffold" in (root / "ARCHITECTURE.md").read_text()
    assert "fresh agent" in (root / "docs/implementation/README.md").read_text()
    assert "evidence" in (root / "logs/README.md").read_text()
    for name in ("AGENTS.md", "CLAUDE.md"):
        guidance = (root / name).read_text()
        assert "## Matters owns outcomes and planning" in guidance
        assert "originating graph, Matter, and conditions" in guidance
        assert "docs/implementation/<slug>.md" in guidance
        assert "matters-beads submit" in guidance
        assert "Repository logs are canonical" in guidance
    output = capsys.readouterr().out
    assert f"Selected graph inside project: {root / '.matters/matters.json'}" in output
    assert "Use Matters to define or select" in output
    assert subprocess.check_output(
        ["git", "-C", root, "rev-parse", "--show-toplevel"], text=True
    ).strip() == str(root)
    assert subprocess.check_output(["git", "-C", root, "remote"]) == b""
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=root, check=True)
    subprocess.run(["git", "-C", root, "add", "."], check=True)
    subprocess.run(["git", "-C", root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "Project baseline"], check=True)
    log = tmp_path / "verification.log"
    beads_verify.execute({"spec": enrolled["repositories"]["app"], "commit": "HEAD",
                          "tests": ["tests/test_starter.py::ProjectTest::test_project_graph_is_readable"]}, log)
    assert log.read_text().count("1 passed") == 2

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
    assert (tmp_path / ".agents/skills/matters/SKILL.md").is_file()
    assert {"Stop", "Interrupt"} <= set(json.loads((tmp_path / ".codex/hooks.json").read_text())["hooks"])
    assert all(not (tmp_path / name).exists() for name in (".git", ".beads", "beads-verification.json", "src", "tests"))
    for name in ("AGENTS.md", "CLAUDE.md"):
        guidance = (tmp_path / name).read_text()
        assert guidance.count("## Matters owns outcomes and planning") == 1
        assert "Beads" not in guidance
    assert (tmp_path / "logs/README.md").is_file()
    assert not (tmp_path / "ARCHITECTURE.md").exists()
    assert resolve_state_path() == alternate
    assert resolve_state_path(graph) == graph
    assert not alternate.exists()
    monkeypatch.delenv("MATTERS_STATE")
    assert resolve_state_path() == graph


def test_init_preserves_existing_git_and_tests(tmp_path, local_bd):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", tmp_path, "remote", "add", "origin", "example"], check=True)
    (tmp_path / "tests").mkdir()
    starter = tmp_path / "tests/test_starter.py"
    starter.write_text("# existing test suite")
    subprocess.run(["git", "-C", tmp_path, "add", "tests"], check=True)
    staged = subprocess.check_output(["git", "-C", tmp_path, "diff", "--cached"])
    assert main(["project", "init", str(tmp_path)]) == 0
    issue = json.loads(subprocess.check_output(["bd", "create", "Existing work", "--json"], cwd=tmp_path))
    skill = tmp_path / ".agents/skills/matters/SKILL.md"
    skill.write_text("custom instructions")
    config = tmp_path / "beads-verification.json"
    custom = json.loads(config.read_text())
    custom["repositories"]["app"]["checks"] = [["make", "check"]]
    config.write_text(json.dumps(custom))
    hooks_path = tmp_path / ".codex/hooks.json"
    hooks = json.loads(hooks_path.read_text())
    own_stop = {"type": "command", "command": "preserve-team-stop"}
    hooks["hooks"]["Stop"].append({"description": "team policy", "hooks": [own_stop]})
    hooks_path.write_text(json.dumps(hooks, indent=4) + "\n")
    codex_config = tmp_path / ".codex/config.toml"
    codex_text = codex_config.read_text() + '\n# operator integration\n[mcp_servers.keep]\ncommand = "keep"\n'
    codex_config.write_text(codex_text)
    guidance = {}
    for name in ("AGENTS.md", "CLAUDE.md"):
        path = tmp_path / name
        guidance[name] = path.read_text() + "\nProject-specific guidance must remain.\n"
        path.write_text(guidance[name])
    custom_docs = {}
    for name in ("README.md", "ARCHITECTURE.md", "docs/implementation/README.md", "logs/README.md"):
        path = tmp_path / name
        custom_docs[name] = path.read_text() + "\nExisting project documentation.\n"
        path.write_text(custom_docs[name])
    assert main(["project", "init", str(tmp_path)]) == 0
    assert subprocess.check_output(["git", "-C", tmp_path, "diff", "--cached"]) == staged
    assert subprocess.run(["git", "-C", tmp_path, "rev-parse", "--verify", "HEAD"], capture_output=True).returncode
    assert json.loads(subprocess.check_output(["bd", "show", issue["id"], "--json"], cwd=tmp_path))[0]["title"] == "Existing work"
    assert skill.read_text() == "custom instructions"
    assert json.loads(config.read_text()) == custom
    assert json.loads((tmp_path / ".beads/matters-verification/config.json").read_text())["repositories"]["app"]["checks"] == [["make", "check"]]
    assert starter.read_text() == "# existing test suite"
    assert json.loads(hooks_path.read_text()) == hooks
    assert codex_config.read_text() == codex_text
    assert all((tmp_path / name).read_text() == text for name, text in guidance.items())
    assert all((tmp_path / name).read_text() == text for name, text in custom_docs.items())
    assert subprocess.check_output(["git", "-C", tmp_path, "remote", "get-url", "origin"]).strip() == b"example"


def test_no_code_readme_and_guidance_survive_upgrade(tmp_path, monkeypatch, local_bd):
    monkeypatch.delenv("MATTERS_STATE", raising=False)
    assert main(["project", "init", str(tmp_path), "--no-code"]) == 0
    readme = (tmp_path / "README.md").read_text()
    assert "matters unlock" in readme
    assert "ARCHITECTURE.md" not in readme
    assert "docs/implementation" not in readme
    for name in ("AGENTS.md", "CLAUDE.md"):
        path = tmp_path / name
        path.write_text(path.read_text() + "\nCustom planning instructions.\n")
    assert main(["project", "init", str(tmp_path)]) == 0
    assert main(["project", "init", str(tmp_path)]) == 0
    assert (tmp_path / "README.md").read_text() == readme
    assert (tmp_path / "ARCHITECTURE.md").is_file()
    assert (tmp_path / "docs/implementation/README.md").is_file()
    for name in ("AGENTS.md", "CLAUDE.md"):
        guidance = (tmp_path / name).read_text()
        assert "Custom planning instructions." in guidance
        assert guidance.count("## Matters owns outcomes and planning") == 1
        assert guidance.count("## Implementation, architecture, and verification") == 1


@pytest.mark.parametrize("override", [None, "other.json", "../shared.json"])
def test_init_reports_graph_selected_from_destination(tmp_path, monkeypatch, capsys, override):
    root = tmp_path / "project"
    if override is None:
        monkeypatch.delenv("MATTERS_STATE", raising=False)
        selected = root / ".matters/matters.json"
    else:
        monkeypatch.setenv("MATTERS_STATE", override)
        selected = (root / override).resolve()
    assert main(["project", "init", str(root), "--no-code"]) == 0
    output = capsys.readouterr().out
    assert f"Project graph (created or preserved): {root / '.matters/matters.json'}" in output
    assert f"Selected graph inside project: {selected}" in output
    assert ("MATTERS_STATE overrides" in output) is (override is not None)
    assert "Use Matters to define or select" in output
    monkeypatch.chdir(root)
    assert resolve_state_path().resolve() == selected
    assert main(["list", "--state", str(root / '.matters/matters.json')]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("name", ["AGENTS.md", "CLAUDE.md", "logs/README.md"])
def test_no_code_rejects_symlink_before_writing_guidance(tmp_path, name):
    outside = tmp_path / "outside.md"
    outside.write_text("Existing content")
    root = tmp_path / "project"
    target = root / name
    target.parent.mkdir(parents=True)
    target.symlink_to(outside)
    with pytest.raises(SystemExit):
        main(["project", "init", str(root), "--no-code"])
    assert outside.read_text() == "Existing content"
    assert not (root / ".matters").exists()
    assert not (root / "README.md").exists()


def test_init_rejects_disabled_follow_hooks_before_scaffolding(tmp_path, capsys):
    (tmp_path / ".codex").mkdir()
    config = tmp_path / ".codex/config.toml"
    config.write_text("[features]\nhooks = false\n")
    with pytest.raises(SystemExit):
        main(["project", "init", str(tmp_path), "--no-code"])
    assert "explicitly disabled" in capsys.readouterr().err
    assert config.read_text() == "[features]\nhooks = false\n"
    assert not (tmp_path / "README.md").exists()
    assert not (tmp_path / ".matters").exists()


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


def test_install_bd_checks_archive_before_publishing_executable(tmp_path, monkeypatch):
    binary = b"#!/bin/sh\nexit 0\n"
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as bundle:
        info = tarfile.TarInfo("./bd")
        info.size = len(binary)
        bundle.addfile(info, io.BytesIO(binary))
    data = archive.getvalue()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(project_beads.platform, "system", lambda: "Linux")
    monkeypatch.setattr(project_beads.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(project_beads, "urlopen", lambda url, timeout: io.BytesIO(data))
    with pytest.raises(ValueError, match="SHA-256"):
        project_beads.beads_executable()
    assert not (tmp_path / ".local/bin/bd").exists()
    monkeypatch.setitem(project_beads.ARCHIVES, ("linux", "amd64"), hashlib.sha256(data).hexdigest())
    installed = project_beads.beads_executable()
    assert installed.read_bytes() == binary and os.access(installed, os.X_OK)
    assert project_beads.beads_executable() == installed
