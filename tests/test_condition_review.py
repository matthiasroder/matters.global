from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import jsonschema
import pytest

from matters import condition_review as r
from matters.condition_review_tools import public_file

OBSERVATION_ID = "obs-0123456789ab"
OTHER_OBSERVATION_ID = "obs-fedcba987654"


def example():
    job = dict(commit="0"*40, key="1"*64, targets=[{}, {}])
    grade = dict(verdict="met", finding="The project check returned the expected total.", observations=[OBSERVATION_ID], next_check="")
    unknown = dict(verdict="unproven", finding="No live deployment tested.", observations=[], next_check="Check production.")
    report = dict(commit=job["commit"], key=job["key"], review_id="a"*24, bead=grade,
                  conditions=[dict(target=0, **grade), dict(target=1, **unknown)])
    return job, report, {OBSERVATION_ID: {"kind":"experiment"}}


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
        rep["conditions"][0]["observations"] = [OTHER_OBSERVATION_ID]
    elif change == "listing_only":
        obs[OBSERVATION_ID]["kind"] = "listing"
    elif change == "missing_action":
        rep["conditions"][1]["next_check"] = ""
    elif change == "no_finding":
        rep["bead"]["finding"] = " "
    else:
        rep["bead"]["verdict"] = "probably"
    with pytest.raises(ValueError):
        r.validate(rep, j, rid, obs)


@pytest.mark.parametrize("item", ["bead", "condition"])
@pytest.mark.parametrize("value", [
    OBSERVATION_ID + " — the experiment passed",
    OBSERVATION_ID + " " + OTHER_OBSERVATION_ID,
    OBSERVATION_ID + ", " + OTHER_OBSERVATION_ID,
    " " + OBSERVATION_ID,
    OBSERVATION_ID + " ",
    "\n" + OBSERVATION_ID,
    OBSERVATION_ID + "\n",
    OBSERVATION_ID + "\t",
    OBSERVATION_ID.upper(),
    "obs-0123456789AB",
    OBSERVATION_ID[:-1],
])
def test_observation_items_reject_malformed_ids_at_schema_boundary(item, value):
    job, report, observations = example()
    grade = report["bead"] if item == "bead" else report["conditions"][0]
    grade["observations"] = [value]
    original = deepcopy(report)
    # Even a trace key cannot make malformed syntax admissible.
    observations[value] = {"kind": "experiment"}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(report, r.SCHEMA)
    with pytest.raises(ValueError, match="Invalid reviewer verdict"):
        r.validate(report, job, report["review_id"], observations)
    assert report == original


def test_well_formed_invented_id_still_requires_recorded_session_membership():
    job, report, observations = example()
    report["bead"]["observations"] = [OTHER_OBSERVATION_ID]
    jsonschema.validate(report, r.SCHEMA)
    with pytest.raises(ValueError, match="observation reference is invalid"):
        r.validate(report, job, report["review_id"], observations)


def test_multiple_recorded_ids_are_separate_observation_items():
    job, report, observations = example()
    observations[OTHER_OBSERVATION_ID] = {"kind": "source"}
    report["bead"]["observations"] = [OBSERVATION_ID, OTHER_OBSERVATION_ID]
    assert r.validate(report, job, report["review_id"], observations) == report


def test_observation_schema_preserves_prose_contract_and_reviewer_version():
    job, report, observations = example()
    report["bead"]["finding"] = OBSERVATION_ID + " — the experiment passed\nDetails remain prose."
    report["conditions"][1]["next_check"] = "Inspect " + OBSERVATION_ID + ", " + OTHER_OBSERVATION_ID + "\nThen retry."
    assert r.validate(report, job, report["review_id"], observations) == report
    assert r.VERSION == 2


def test_closed_gate_requires_saved_verdict_and_matching_trace(tmp_path):
    j, rep, obs = example()
    receipt = tmp_path / ("review-" + rep["review_id"])
    receipt.mkdir()
    (receipt / "verdict.json").write_text(json.dumps(rep))
    (receipt / "observations.jsonl").write_text(json.dumps(dict(id=OBSERVATION_ID, **obs[OBSERVATION_ID]))+"\n")
    r.require_approval(j, {"review":{"report":rep}}, tmp_path)
    altered = deepcopy(rep)
    altered["bead"]["finding"] += " changed"
    with pytest.raises(ValueError):
        r.require_approval(j, {"review":{"report":altered}}, tmp_path)
    with pytest.raises(ValueError):
        r.require_approval(j, {}, tmp_path)
    (receipt / "observations.jsonl").write_text(json.dumps(dict(id=OTHER_OBSERVATION_ID, kind="experiment"))+"\n")
    with pytest.raises(ValueError, match="observation reference is invalid"):
        r.require_approval(j, {"review":{"report":rep}}, tmp_path)


@pytest.mark.parametrize("name", ["../a.py",".git/config","docs/.env","server_api_token.py","credential.json","/root/a.py"])
def test_source_tool_excludes_private_or_outside_files(name):
    assert not public_file(name)


def test_agent_role_in_repo_is_the_packaged_role():
    checkout = Path(__file__).resolve().parents[1]
    assert (checkout / ".codex/agents/condition-reviewer.toml").read_bytes() == r.ROLE.read_bytes()


def test_only_project_defined_experiments_can_run(tmp_path):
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
    jsonschema.validate(result["id"], r.OBSERVATION_ID)
    assert json.loads(trace.read_text()) == result
    job, report, _ = example()
    report["bead"]["observations"] = [result["id"]]
    report["conditions"][0]["observations"] = [result["id"]]
    assert r.validate(report, job, report["review_id"], {result["id"]: result}) == report


@pytest.mark.skipif(not shutil.which("bd"), reason="requires installed Beads 1.3.2+")
def test_malformed_scripted_review_blocks_and_fresh_submit_retry_reuses_checks(tmp_path, monkeypatch):
    from matters import beads_verify as v

    # Keep the real CLI, Beads workspace, Git configuration and reviewer transport
    # entirely within this test. Only the Codex model transport is scripted.
    for name in list(os.environ):
        if name.startswith(("BD_", "BEADS_", "GIT_", "DOLT_")):
            monkeypatch.delenv(name)
    home, workspace, repo, bin_dir = [tmp_path / name for name in ("home", "workspace", "repo", "bin")]
    for path in (home, workspace, repo, bin_dir):
        path.mkdir()
    for name, value in dict(HOME=home, XDG_CONFIG_HOME=home / "config", XDG_DATA_HOME=home / "data",
                            XDG_CACHE_HOME=home / "cache", GIT_CONFIG_NOSYSTEM=1,
                            BD_NON_INTERACTIVE=1).items():
        monkeypatch.setenv(name, str(value))
    fake = bin_dir / "codex"
    fake.write_text("#!" + sys.executable + "\n" + (Path(__file__).parent /
        "fixtures/condition_review/scripted_reviewer.py").read_text())
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])

    def cmd(*args, cwd=workspace, ok=True):
        proc = subprocess.run(args, cwd=cwd, text=True, capture_output=True, timeout=90)
        assert (proc.returncode == 0) == ok, (args, proc.stdout, proc.stderr)
        return proc.stdout

    for folder in (workspace, repo):
        cmd("git", "init", "-q", cwd=folder)
        cmd("git", "config", "user.email", "test@example.invalid", cwd=folder)
        cmd("git", "config", "user.name", "Reviewer Test", cwd=folder)
    cmd("bd", "init", "--non-interactive", "--prefix", "demo")
    (repo / "README.md").write_text("The feature is available after this change.\n")
    (repo / "feature.py").write_text("available = False\n")
    (repo / "accept.py").write_text("from feature import available\nassert available\n")
    cmd("git", "add", ".", cwd=repo)
    cmd("git", "commit", "-qm", "before", cwd=repo)
    base = cmd("git", "rev-parse", "HEAD", cwd=repo).strip()
    (repo / "feature.py").write_text("available = True\n")
    cmd("git", "commit", "-qam", "available", cwd=repo)
    graph = tmp_path / "graph.json"
    graph.write_text(json.dumps({"schema_version": 2, "matters": ["launch"], "dependencies": [],
        "conditions": {"launch": [{"label": "Live customers can use the feature", "truth": False}]}}))
    before_graph = graph.read_bytes()
    target = {"matter_id": "launch", "condition_label": "Live customers can use the feature",
              "condition_position": 1, "state_path": str(graph), "role": "contributes"}
    counter = tmp_path / "checks-count"
    v.put(workspace / v.FILENAME, {"repositories": {"app": {
        "path": str(repo), "checks": [[sys.executable, "-c",
            f"from pathlib import Path; Path({str(counter)!r}).open('a').write('run\\n')"]],
        "acceptance_check": [sys.executable, "{test}"],
        "review": {"experiments": {"feature": [sys.executable, "accept.py"]}},
    }}, "graphs": [str(graph)]})
    cli = [sys.executable, str(v.SCRIPT), "--workspace", str(workspace)]
    cmd(*cli, "install")
    ident = json.loads(cmd("bd", "create", "Implement feature", "--type", "task", "--acceptance",
        "Feature is available in this build", "--metadata",
        json.dumps({"matters_triage": {"targets": [target]}}), "--json"))["id"]
    cmd("bd", "update", ident, "--status", "in_progress")
    malformed = bin_dir / "malformed-observation"
    malformed.touch()
    args = [*cli, "submit", ident, "--base", base, "--test", "accept.py"]
    blocked = json.loads(cmd(*args, ok=False))
    assert blocked["state"] == "review_blocked"
    assert "Invalid reviewer verdict" in blocked["review_error"]
    job = v.read(v.issue_dir(workspace, ident) / "current.json")
    attempt = v.issue_dir(workspace, ident) / job["key"]
    first = next(attempt.glob("review-*"))
    first_assignment = v.read(first / "assignment.json")
    first_observation = json.loads((first / "observations.jsonl").read_text())
    jsonschema.validate(first_observation["id"], r.OBSERVATION_ID)
    assert not (first / "verdict.json").exists()
    assert counter.read_text().splitlines() == ["run"]
    assert json.loads(cmd("bd", "show", ident, "--json"))[0]["status"] == v.AWAITING
    cmd("bd", "close", ident, ok=False)

    malformed.unlink()
    # Removing the transport fault alone cannot reuse or repair the bad report.
    assert json.loads(cmd(*args, ok=False)) == blocked
    assert list(attempt.glob("review-*")) == [first]
    success = json.loads(cmd(*args, "--retry"))
    assert success["state"] == "closed"
    assert success["key"] == blocked["key"] == job["key"]
    assert success["log"] == blocked["log"]
    assert counter.read_text().splitlines() == ["run"]
    assert len(list(attempt.glob("checks-*.log"))) == 1
    report = success["review"]["report"]
    assert report["review_id"] != first_assignment["review_id"]
    assert report["conditions"][0]["verdict"] == "unproven"
    receipt = Path(success["review"]["evidence"])
    saved_observation = json.loads((receipt / "observations.jsonl").read_text())
    assert report["bead"]["observations"] == [saved_observation["id"]]
    assert report["bead"]["observations"] != [first_observation["id"]]
    jsonschema.validate(report, r.SCHEMA)
    r.require_approval(job, success, attempt)
    assert len(list(attempt.glob("review-*"))) == 2
    assert not (first / "verdict.json").exists()
    assert graph.read_bytes() == before_graph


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
