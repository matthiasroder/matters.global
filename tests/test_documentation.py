import json
import shutil
import sys
from pathlib import Path

import pytest

from matters import beads_verify as bv
from matters import documentation as d
from matters.documentation_tools import DocsTools, git


def repo(p, files):
    p.mkdir()
    git(p, "init", "-q", "-b", "main")
    git(p, "config", "user.name", "Test")
    git(p, "config", "user.email", "test@example.invalid")
    for f, s in files.items():
        (p / f).parent.mkdir(exist_ok=True, parents=True)
        (p / f).write_text(s)
    return commit(p)


def commit(p):
    git(p, "add", ".")
    git(p, "commit", "-qm", "fixture")
    return d.revision(p, "HEAD")


@pytest.fixture
def case(tmp_path, monkeypatch):
    import os

    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "codex"
    fake.write_text(
        "#!"
        + sys.executable
        + "\n"
        + (Path(__file__).parent / "fixtures/condition_review/scripted_reviewer.py").read_text()
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir) + os.pathsep + os.environ["PATH"])
    src, owner = tmp_path / "src", tmp_path / "manual"
    base = repo(src, {"feature.py": "version=1\n"})
    (src / "feature.py").write_text("version=2\n")
    commit(src)
    (src / "test.py").write_text("assert 2 > 1\n")
    sha = commit(src)
    repo(owner, {"README.md": "It was before.\n", "docs/more.md": "Other topic\n"})
    cfg = d.enroll(
        tmp_path,
        {
            "path": str(src),
            "documentation": {
                "repo": "manual",
                "paths": ["README.md", "docs"],
                "checks": [
                    [
                        sys.executable,
                        "-c",
                        'from pathlib import Path; assert "after" in Path("README.md").read_text()',
                    ]
                ],
            },
        },
    )
    job = {
        "key": "a" * 64,
        "id": "demo-1",
        "base": base,
        "commit": sha,
        "targets": [],
        "criterion": "Version two",
        "spec": {"path": str(src), "documentation": cfg},
    }
    attempt = bv.issue_dir(tmp_path, job["id"]) / job["key"]
    proof = attempt / ("review-" + "b" * 24)
    proof.mkdir(parents=True)
    (proof / "observations.jsonl").write_text(
        json.dumps({"id": "obs", "observation": "Version two"}) + "\n"
    )
    bv.put(attempt.parent / "current.json", job)
    out = {
        "review": {"report": {"review_id": "b" * 24, "bead": {"verdict": "met"}, "conditions": []}}
    }
    return tmp_path, src, owner, job, attempt, out


def advance(case, current=lambda: None):
    root, _, _, job, a, out = case
    return d.advance(root, job, out, a, current)


def test_separate_docs_repository_accepts_only_verified_content(case):
    _root, src, owner, job, a, out = case
    status, r = advance(case)
    assert status == "docs_needs_acceptance" and r["status"] == "draft"
    assert (owner / "README.md").read_text() == "It was before.\n"
    assert not (src / "README.md").exists()
    session = a / "documentation" / r["impact"]["session_id"]
    assert bv.read(session / "assignment.json")["changed_files"] == ["feature.py", "test.py"]
    assert r["checks"] and Path(r["checks"][0]["log"]).exists()
    count = len(list((a / "documentation").glob("*/result.json")))
    assert advance(case)[1]["draft"] == r["draft"]
    assert len(list((a / "documentation").glob("*/result.json"))) == count
    out["documentation"] = r
    with pytest.raises(ValueError, match="not complete"):
        d.require(job, out, a)
    # Independent owner performs a squash with additional edits on the same page.
    (owner / "README.md").write_text("It is after.\nMore detail.\n")
    accepted = commit(owner)
    status, r = advance(case)
    assert status == "passed" and r["accepted"] == accepted and r["status"] == "accepted_equivalent"
    out["documentation"] = r
    d.require(job, out, a)
    (owner / "README.md").write_text("Reverted before.\n")
    commit(owner)
    with pytest.raises(ValueError, match="changed"):
        d.require(job, out, a)


def test_no_edit_and_missing_decision_evidence(case):
    _, _, owner, j, a, out = case
    (owner / "README.md").write_text("It is after.\n")
    commit(owner)
    status, r = advance(case)
    assert (status, r["status"]) == ("passed", "no_edit") and "writer" not in r
    out["documentation"] = r
    d.require(j, out, a)
    trace = a / "documentation" / r["impact"]["session_id"] / "observations.jsonl"
    trace.write_text("")
    with pytest.raises(ValueError, match="Unknown documentation observation"):
        d.require(j, out, a)


def test_failed_project_check_creates_no_draft(case):
    _, _, owner, j, _, _ = case
    j["spec"]["documentation"]["checks"] = [[sys.executable, "-c", "raise SystemExit(4)"]]
    with pytest.raises(ValueError, match="check failed"):
        advance(case)
    assert not git(owner, "for-each-ref", "refs/heads/feature")


def test_second_bead_can_share_draft(case):
    root, src, owner, j, a, out = case
    _, one = advance(case)
    other = dict(j, key="c" * 64, id="demo-2")
    b = bv.issue_dir(root, other["id"]) / other["key"]
    b.mkdir(parents=True)
    shutil.copytree(a / ("review-" + "b" * 24), b / ("review-" + "b" * 24))
    bv.put(b.parent / "current.json", other)
    state, two = advance((root, src, owner, other, b, out))
    assert state == "docs_needs_acceptance" and two["draft"] == one["draft"] and "writer" not in two


@pytest.mark.parametrize(
    "filename",
    [
        "../README.md",
        ".git/config",
        "docs/.env",
        "docs/secret.md",
        "code.py",
        "docs/../../outside.md",
    ],
)
def test_writer_scope_is_enforced(case, filename):
    _, _, owner, j, _, _ = case
    with pytest.raises(ValueError):
        d.apply_edits(
            owner,
            j["spec"]["documentation"],
            {"files": [filename]},
            [{"path": filename, "old": "", "new": "bad"}],
        )
    assert not git(owner, "status", "--porcelain")


def test_writer_cannot_follow_symlink(case, tmp_path):
    _, _, owner, j, _, _ = case
    (owner / "docs" / "elsewhere").symlink_to(tmp_path, target_is_directory=True)
    name = "docs/elsewhere/out.md"
    with pytest.raises(ValueError, match="Unsafe"):
        d.apply_edits(
            owner,
            j["spec"]["documentation"],
            {"files": [name]},
            [{"path": name, "old": "", "new": "bad"}],
        )
    assert not (tmp_path / "out.md").exists()


def test_base_is_not_guessed_from_last_commit(case):
    _, src, _, job, _, _ = case
    with pytest.raises(ValueError, match="--base"):
        d.base_for(src, job["commit"], None)
    assert d.base_for(src, job["commit"], job["base"]) == job["base"]
    with pytest.raises(ValueError, match="precede"):
        d.base_for(src, job["commit"], job["commit"])


def test_docs_tools_can_search_and_inspect_complete_change(case):
    root, src, owner, j, _, _ = case
    t = DocsTools(
        {
            "trace": str(root / "trace"),
            "code": {"repo": src, "rev": j["commit"]},
            "base": j["base"],
            "docs": {"repo": owner, "rev": "HEAD"},
            "paths": ["README.md", "docs"],
        }
    )
    assert "+version=2" in t.change("feature.py")["text"]
    assert "README.md:1" in t.search("before")["text"]
    with pytest.raises(ValueError):
        t.read("docs", "feature.py")


def test_roles_are_packaged_and_visible_in_the_repository():
    for role in ("documentation-writer", "documentation-reviewer"):
        assert (
            Path(d.__file__).parents[2] / ".codex/agents" / (role + ".toml")
        ).read_bytes() == Path(d.__file__).with_name(role + ".toml").read_bytes()


def test_manual_fix_after_failed_writer_must_pass_checks(case, monkeypatch):
    _, _, owner, j, a, out = case
    fail = [sys.executable, "-c", "raise SystemExit(3)"]
    j["spec"]["documentation"]["checks"] = [fail]
    with pytest.raises(ValueError, match="check failed"):
        advance(case)
    (owner / "README.md").write_text("It is after.\n")
    commit(owner)
    with pytest.raises(ValueError, match="check failed"):
        advance(case)
    j["spec"]["documentation"]["checks"] = []
    status, decision = advance(case)
    assert (status, decision["status"]) == ("passed", "accepted_equivalent")
    out["documentation"] = decision
    d.require(j, out, a)


def test_already_documented_change_runs_checks_without_writer(case):
    root, src, _, j, a, out = case
    (src / "README.md").write_text("It is after.\n")
    j["commit"] = commit(src)
    j["spec"]["documentation"] = d.enroll(
        root, {"path": str(src), "documentation": {"checks": [[sys.executable, "-c", "print(42)"]]}}
    )
    status, r = advance(case)
    assert status == "passed" and r["validation"] and r["checks"] and "writer" not in r
    out["documentation"] = r
    d.require(j, out, a)
    (src / "feature.py").write_text("version=3\n")
    commit(src)
    with pytest.raises(ValueError, match="changed submitted code"):
        d.require(j, out, a)


def test_required_edit_cannot_touch_executable_docs(case):
    _, _, owner, j, _, _ = case
    fn = "docs/Example.mdx"
    with pytest.raises(ValueError, match="executable"):
        d.apply_edits(
            owner,
            j["spec"]["documentation"],
            {"files": [fn]},
            [{"path": fn, "old": "", "new": "export const i=1"}],
        )
    assert not (owner / fn).exists()


def test_superseded_job_does_not_expose_a_draft(case):
    _, _, owner, _, _, _ = case

    def stopped():
        raise ValueError("superseded")

    with pytest.raises(ValueError, match="superseded"):
        advance(case, stopped)
    assert not git(owner, "for-each-ref", "refs/heads/feature")


def test_reviewer_cannot_approve_existing_docs_with_just_a_listing(case):
    _, _, _, _, a, _ = case
    _, r = advance(case)
    s = a / "documentation" / r["impact"]["session_id"]
    q = bv.read(s / "assignment.json")
    trace = d.trace_for(s)
    result = dict(
        r["impact"],
        decision="no_edit",
        files=[],
        evidence=[i for i, o in trace.items() if o["action"] == "files"],
    )
    with pytest.raises(ValueError, match="file list"):
        d.validate_decision(result, q, trace)


def test_interrupted_draft_is_recovered_without_second_writer(case, monkeypatch):
    _, _, owner, j, a, _ = case
    original = d.expose_draft

    def interrupt(*args):
        raise OSError("interrupted before branch export")

    monkeypatch.setattr(d, "expose_draft", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        advance(case)
    path = a / "documentation" / "progress.json"
    saved = bv.read(path)
    assert saved["status"] == "prepared" and not git(owner, "for-each-ref", "refs/heads/feature")
    monkeypatch.setattr(d, "expose_draft", original)
    monkeypatch.setattr(
        d, "session", lambda *a, **kw: pytest.fail("Draft recovery repeated agent work")
    )
    status, recovered = advance(case)
    assert status == "docs_needs_acceptance" and saved["draft"] == recovered["draft"]
    assert d.revision(owner, recovered["draft"]["ref"]) == recovered["draft"]["commit"]
