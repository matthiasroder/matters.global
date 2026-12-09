from copy import deepcopy
import json
from pathlib import Path
import pytest

from matters import condition_review as r
from matters.condition_review_tools import public_file


def example():
    job = dict(commit="0"*40, key="1"*64, targets=[{}, {}])
    grade = dict(verdict="met", finding="The project check returned the expected total.", observations=["a"], next_check="")
    unknown = dict(verdict="unproven", finding="No live deployment tested.", observations=[], next_check="Check production.")
    report = dict(commit=job["commit"], key=job["key"], review_id="a"*24, bead=grade,
                  conditions=[dict(target=0, **grade), dict(target=1, **unknown)])
    return job, report, {"a": {"kind":"experiment"}}


def test_complete_report_distinguishes_task_and_outcome():
    j, rep, obs = example()
    assert r.validate(rep, j, rep["review_id"], obs) == rep


@pytest.mark.parametrize("change", ["commit","key","review_id","missing","duplicate","evidence","invented",
                                    "listing_only","missing_action","no_finding","wrong_grade"])
def test_invalid_report_is_rejected(change):
    j, rep, obs = example()
    rid = rep["review_id"]
    if change in ("commit","key","review_id"):
        rep[change] = "stale"
    elif change == "missing":
        rep["conditions"].pop()
    elif change == "duplicate":
        rep["conditions"][1]["target"] = 0
    elif change == "evidence":
        rep["bead"]["observations"] = []
    elif change == "invented":
        rep["conditions"][0]["observations"] = ["does-not-exist"]
    elif change == "listing_only":
        obs["a"]["kind"] = "listing"
    elif change == "missing_action":
        rep["conditions"][1]["next_check"] = ""
    elif change == "no_finding":
        rep["bead"]["finding"] = " "
    else:
        rep["bead"]["verdict"] = "probably"
    with pytest.raises(ValueError):
        r.validate(rep, j, rid, obs)


def test_closed_gate_requires_saved_verdict_and_matching_trace(tmp_path):
    j, rep, obs = example()
    receipt = tmp_path / ("review-" + rep["review_id"])
    receipt.mkdir()
    (receipt / "verdict.json").write_text(json.dumps(rep))
    (receipt / "observations.jsonl").write_text(json.dumps(dict(id="a", **obs["a"]))+"\n")
    r.require_approval(j, {"review":{"report":rep}}, tmp_path)
    altered = deepcopy(rep)
    altered["bead"]["finding"] += " changed"
    with pytest.raises(ValueError):
        r.require_approval(j, {"review":{"report":altered}}, tmp_path)
    with pytest.raises(ValueError):
        r.require_approval(j, {}, tmp_path)


@pytest.mark.parametrize("name", ["../a.py",".git/config","docs/.env","server_api_token.py","credential.json","/root/a.py"])
def test_source_tool_excludes_private_or_outside_files(name):
    assert not public_file(name)


def test_agent_role_in_repo_is_the_packaged_role():
    checkout = Path(__file__).resolve().parents[1]
    assert (checkout / ".codex/agents/condition-reviewer.toml").read_bytes() == r.ROLE.read_bytes()


def test_only_project_defined_experiments_can_run(tmp_path):
    import subprocess
    import sys
    from matters.condition_review_tools import ReviewTools

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "check.py").write_text("print(2 + 3)")
    cmd = [sys.executable, "check.py"]
    cfg = r.config_for({"review": {"experiments": {"totals": cmd}}})
    trace = tmp_path / "trace.jsonl"
    tools = ReviewTools({"checkout": str(tmp_path), "trace": str(trace),
                         "commands": cfg["experiments"], "environment": {}})
    with pytest.raises(ValueError, match="enrolled experiment"):
        tools.experiment("unregistered")
    assert not trace.exists()
    result = tools.experiment("totals")
    assert result["observation"].splitlines() == ["Exit 0", "5"]
    assert json.loads(trace.read_text()) == result


def test_repository_enrollment_has_runnable_project_experiments():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "beads-verification.json").read_text())
    experiments = r.config_for(config["repositories"]["matters.global"])["experiments"]
    assert experiments
    for command in experiments.values():
        assert command[1:4] == ["-m", "pytest", "-q"]
        assert command[4:]
        for selector in command[4:]:
            path = root / selector.split("::", 1)[0]
            assert path.is_file(), selector
            assert path.resolve().is_relative_to(root)


def test_unknown_review_configuration_requires_reenrollment():
    with pytest.raises(ValueError, match="only project-defined experiments"):
        r.config_for({"review": {"obsolete_option": ["unexpected"]}})


def test_reviewer_declares_only_source_and_project_check_tools(tmp_path):
    cmd = r.cli_command(tmp_path, tmp_path / "packet", tmp_path / "out", tmp_path / "schema", "review")
    names = next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("mcp_servers.review.enabled_tools="))
    assert json.loads(names) == ["find_files", "inspect_source", "experiment"]


def test_submission_superseded_during_review_cannot_close(tmp_path, monkeypatch):
    from matters import beads_verify as v
    job, report, _ = example()
    job.update(id="bead-1", gate="gate-1", criterion="works", reviewer_version=r.VERSION,
               tests=["test.py"], targets=[{"state_path":"/graph", "matter_id":"m", "condition_label":"works"}])
    directory = v.issue_dir(tmp_path,job["id"])
    v.put(directory / "current.json", job)
    v.put(directory / job["key"] / "result.json", {"state":"passed","log":"checks.log"})
    monkeypatch.setattr(v,"bd",lambda *_: [{"status":v.AWAITING, "acceptance_criteria":job["criterion"],
        "metadata":{"matters_triage":{"targets":job["targets"]},"matters_verification":job["key"]}}])
    monkeypatch.setattr(v,"review_context", lambda *_:[{}])
    def changing(*args):
        v.put(directory / "current.json", dict(job,key="2"*64))
        return {"report":report}
    monkeypatch.setattr(r,"independent_review", changing)
    monkeypatch.setattr(v,"finish", lambda *_:pytest.fail("Stale independent review reached closure"))
    with pytest.raises(ValueError,match="superseded during review"):
        v.verify(tmp_path, job["id"])
