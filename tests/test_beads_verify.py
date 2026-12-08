import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

import pytest

from matters import beads_verify as verify


@pytest.mark.parametrize("value", ["-x", "@args", "/tmp/file.py", "../x", "tests/../../x", "test\nfile"])
def test_acceptance_selector_is_a_test_in_the_submitted_repository(value):
    with pytest.raises(ValueError):
        verify.test_selector(value)


def test_current_condition_binding_is_required():
    with pytest.raises(ValueError, match="Missing linked"):
        verify.bindings({"acceptance_criteria": "works"})


@pytest.mark.skipif(not shutil.which("bd"), reason="requires installed Beads 1.3.2+")
def test_real_beads_verifier(tmp_path, monkeypatch):
    # Isolate all state from the real Beads workspace and every user/global database.
    for name in list(os.environ):
        if name.startswith(("BD_", "BEADS_", "GIT_", "DOLT_")):
            monkeypatch.delenv(name)
    home, workspace, repo = [tmp_path / name for name in ("home", "workspace", "repo")]
    for path in (home, workspace, repo):
        path.mkdir()
    for name, value in dict(HOME=home, XDG_CONFIG_HOME=home / "config", XDG_DATA_HOME=home / "data",
                            XDG_CACHE_HOME=home / "cache", GIT_CONFIG_NOSYSTEM=1,
                            BD_NON_INTERACTIVE=1).items():
        monkeypatch.setenv(name, str(value))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "codex"
    fake.write_text("#!" + sys.executable + "\n" + (Path(__file__).parent /
        "fixtures/condition_review/scripted_reviewer.py").read_text())
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    cli = [sys.executable, str(verify.SCRIPT), "--workspace", str(workspace)]

    def cmd(*args, cwd=workspace, ok=True, payload=None):
        proc = sp.run(args, cwd=cwd, input=payload, text=True, capture_output=True, timeout=90)
        if ok:
            assert proc.returncode == 0, (args, proc.stdout, proc.stderr)
        else:
            assert proc.returncode != 0, (args, proc.stdout)
        return proc.stdout

    for folder in (workspace, repo):
        cmd("git", "init", "-q", cwd=folder)
        cmd("git", "config", "user.email", "test@example.invalid", cwd=folder)
        cmd("git", "config", "user.name", "Verifier Test", cwd=folder)
    cmd("bd", "init", "--non-interactive", "--prefix", "demo")
    cmd("bd", "config", "set", "status.custom", "existing")
    counter = tmp_path / "count"
    source = repo / "feature.py"
    source.write_text("available = False\n")
    (repo / "README.md").write_text("The example says before.\n")
    (repo / "accept.py").write_text("from feature import available\nassert available\n")
    # Repo-wide and criterion-specific checks verify different things.
    spec = {"path": str(repo), "checks": [[sys.executable, "-c",
        f"from pathlib import Path; Path({str(counter)!r}).open('a').write('run\\n')"]],
        "acceptance_check": [sys.executable, "{test}"],
        "review": {"experiments": {"feature": [sys.executable, "accept.py"]}}}
    verify.put(workspace / verify.FILENAME, {"repositories": {"app": spec}, "graphs": [str(tmp_path / "graph.json")]})
    cmd("git", "add", ".", cwd=repo)
    cmd("git", "commit", "-qm", "red", cwd=repo)
    cmd(*cli, "install")
    hook = workspace / ".beads/hooks/on_update"
    assert os.access(hook, os.X_OK)
    original = hook.read_text()
    cmd(*cli, "install")
    assert original == hook.read_text()
    assert json.loads(cmd("bd", "config", "get", "status.custom", "--json"))["value"] == "existing,awaiting_verification"

    graph = tmp_path / "graph.json"
    graph.write_text(json.dumps({"schema_version": 2, "matters": ["launch"], "dependencies": [],
        "conditions": {"launch": [{"label": "Live customers can use the feature", "truth": False}]}}))
    before = graph.read_bytes()
    target = {"matter_id": "launch", "condition_label": "Live customers can use the feature",
              "condition_position": 1, "state_path": str(graph), "role": "contributes"}
    metadata = json.dumps({"matters_triage": {"targets": [target]}, "unrelated": True})
    ident = json.loads(cmd("bd", "create", "Implement feature", "--type", "task", "--acceptance",
                           "Feature is available in this build", "--metadata", metadata, "--json"))["id"]
    cmd("bd", "update", ident, "--status", "in_progress")

    def show(issue_id):
        return json.loads(cmd("bd", "show", issue_id, "--json"))[0]

    args = [*cli, "submit", ident, "--test", "accept.py"]
    # A dirty working tree would pass, but the committed version fails.
    source.write_text("available = True\n")
    failure = json.loads(cmd(*args, ok=False))
    assert failure["state"] == "failed" and "Check exited" in failure["error"]
    cmd("bd", "close", ident, ok=False)
    assert show(ident)["status"] == verify.AWAITING
    cmd(*args, ok=False)
    assert counter.read_text().splitlines() == ["run"]

    # Exercise the actual on_update path WITHOUT submit's synchronous fallback.
    gate = json.loads(cmd("bd", "gate", "create", "--blocks", ident, "--type", "human",
                          "--title", "Independent release check", "--json"))["id"]
    cmd("git", "commit", "-qam", "green", cwd=repo)
    (bin_dir / "hold").touch()
    key = verify.register(workspace, argparse.Namespace(id=ident, repo=None, commit="HEAD", test=["accept.py"], retry=False))
    path = verify.issue_dir(workspace, ident) / key / "result.json"
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline and (not path.exists() or verify.read(path)["state"] == "passed"):
        time.sleep(.1)
    assert path.exists(), "on_update did not wake the worker"
    assert verify.read(path)["state"] == "review_unproven"
    assert show(ident)["status"] == verify.AWAITING
    assert verify.read(path)["review"]["report"]["bead"]["verdict"] == "unproven"
    cmd("bd", "close", ident, ok=False)
    (bin_dir / "hold").unlink()
    fake.rename(bin_dir / "offline-codex")
    # Keep a deterministic unavailable executable ahead of any host Codex.
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(0o755)
    assert json.loads(cmd(*args, "--retry", ok=False))["state"] == "review_blocked"
    cmd("bd", "close", ident, ok=False)
    (bin_dir / "offline-codex").replace(fake)
    (bin_dir / "docs-hold").touch()
    undecided = json.loads(cmd(*args, "--retry", ok=False))
    assert undecided["state"] == "docs_cannot_decide"
    assert show(ident)["status"] == verify.AWAITING
    (bin_dir / "docs-hold").unlink()
    waiting = json.loads(
        cmd(*cli, "resume", ident, "--retry", "--docs-note", "Inspect the local README", ok=False)
    )
    assert waiting["state"] == "docs_needs_acceptance"
    draft = waiting["documentation"]["draft"]
    assert draft["files"] == ["README.md"]
    assert "before" in (repo / "README.md").read_text()
    assert "after" in cmd("git", "show", draft["ref"] + ":README.md", cwd=repo)
    assert json.loads(cmd(*cli, "docs-status", "--reconcile"))[0]["draft"] == draft
    cmd("bd", "close", ident, ok=False)
    cmd("git", "merge", "--ff-only", draft["ref"], cwd=repo)
    cmd("git", "branch", "-d", draft["ref"].removeprefix("refs/heads/"), cwd=repo)
    cmd(*cli, "resume", ident, ok=False)  # Other release gate still holds.

    cmd("bd", "comments", "add", ident, "Repeat update")
    cmd(*cli, "resume", ident, ok=False)
    job = verify.read(path.parent.parent / "current.json")
    assert show(job["gate"])["status"] != "closed", "a blocked delivery must roll back gate resolution"
    assert show(ident)["status"] != "closed"
    cmd("bd", "gate", "resolve", gate)
    success = json.loads(cmd(*cli, "resume", ident))
    assert success["state"] == "closed" and success["targets"] == [target]
    assert success["documentation"]["status"] == "accepted"
    assert success["documentation"]["accepted"] == draft["commit"]
    assert json.loads(cmd(*cli,"docs-status"))==[]
    assert success["review"]["report"]["bead"]["verdict"] == "met"
    assert success["review"]["report"]["conditions"][0]["verdict"] == "unproven"
    assert len(list(path.parent.glob("review-*/verdict.json"))) == 2
    assert show(ident)["metadata"]["unrelated"] is True
    assert show(ident)["status"] == show(job["gate"])["status"] == "closed"
    # Simulate interruption after the atomic Beads update but before saving the
    # final receipt. Recovery must prove this verifier did the close and reuse tests.
    checkpoint = dict(success, state="passed")
    verify.put(path, checkpoint)
    assert json.loads(cmd(*cli, "resume", ident)) == success
    assert json.loads(cmd(*args,"--commit",success["commit"])) == success
    assert counter.read_text().splitlines() == ["run", "run"]
    assert success["graph_at_closure"][0]["condition_met"] is False
    assert graph.read_bytes() == before
    assert json.loads(cmd(*cli, "pending"))[0]["id"] == ident
    cmd(*cli, "reviewed", ident, "--commit", success["commit"], "--evidence",
        "Code verified. Production availability still needs deployment evidence.")
    assert json.loads(cmd(*cli, "pending")) == []
    hook.write_text("#!/bin/sh\n# pre-existing operator hook\n")
    cmd(*cli, "install", ok=False)
    assert "pre-existing operator hook" in hook.read_text()


@pytest.mark.parametrize("case", ["", "<testcase><skipped/></testcase>", "<testcase><failure/></testcase>"])
def test_acceptance_report_requires_executed_passing_tests(tmp_path, case):
    report = tmp_path / "report.xml"
    report.write_text(f"<testsuite>{case}</testsuite>")
    with pytest.raises(ValueError, match="did not all run and pass"):
        verify.check_junit(report)
    report.write_text("<testsuite><testcase/></testsuite>")
    verify.check_junit(report)


def test_superseded_submission_cannot_close(tmp_path, monkeypatch):
    directory = verify.issue_dir(tmp_path, "id-1")
    key = "a" * 64
    current = directory / "current.json"
    job = dict(id="id-1", key=key, gate="gate-1", commit="1" * 40, criterion="works",
               targets=[{"state_path": "/graph", "matter_id": "m", "condition_label": "works"}], tests=["accept.py"])
    verify.put(current, job)
    monkeypatch.setattr(verify, "bd", lambda *args: [{"status": verify.AWAITING,
        "acceptance_criteria": "works", "metadata": {"matters_verification": key,
        "matters_triage": {"targets": job["targets"]}}}])
    monkeypatch.setattr(verify, "execute", lambda *_: verify.put(current, dict(job, key="b" * 64)))
    monkeypatch.setattr(verify, "finish", lambda *_: pytest.fail("A stale commit reached the closing step"))
    with pytest.raises(ValueError, match="superseded"):
        verify.verify(tmp_path, "id-1", expected=key)
