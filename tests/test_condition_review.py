from copy import deepcopy
import json
from pathlib import Path
import pytest

from matters import condition_review as r
from matters.condition_review_tools import public_file


def example():
    job = dict(commit="0"*40, key="1"*64, targets=[{}, {}], surface="browser")
    grade = dict(verdict="met", finding="Observed in a new browser session.", observations=["a"], next_check="")
    unknown = dict(verdict="unproven", finding="No live deployment tested.", observations=[], next_check="Check production.")
    report = dict(commit=job["commit"], key=job["key"], review_id="a"*24, bead=grade,
                  conditions=[dict(target=0, **grade), dict(target=1, **unknown)])
    return job, report, {"a": {"kind":"browser"}}


def test_complete_report_distinguishes_task_and_outcome():
    j, rep, obs = example()
    assert r.validate(rep, j, rep["review_id"], obs) == rep


@pytest.mark.parametrize("change", ["commit","key","review_id","missing","duplicate","evidence","invented",
                                    "no_browser","missing_action","no_finding","wrong_grade"])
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
    elif change == "no_browser":
        obs["a"]["kind"] = "source"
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


def test_reviewer_tools_can_verify_a_password_change_without_recording_passwords(tmp_path):
    import asyncio
    import os
    import shutil
    import subprocess
    import sys
    pytest.importorskip("playwright.async_api")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        if not Path(pw.chromium.executable_path).exists():
            pytest.skip("install Chromium to run the disposable browser test")
    from matters.condition_review_tools import ReviewTools
    site = Path(__file__).parent / "fixtures/condition_review/password_site.py"
    shutil.copy(site, tmp_path / "site.py")
    subprocess.run(["git","init","-q"], cwd=tmp_path, check=True)
    inputs = {"user":"fixture@example.invalid","old_password":"fixture-old-value","new_password":"fixture-new-value"}
    env = {**os.environ, **{"REVIEW_FIXTURE_" + k.upper():v for k,v in inputs.items()}}
    trace = tmp_path / "trace.jsonl"
    async def verify_flow(t):
        try:
            async def fill(name, fixture):
                return await t.browse("fill", name=name, fixture=fixture)
            async def click(name):
                return await t.browse("click", "button", name)
            await t.browse("observe")
            await fill("User","user")
            await fill("Password","old_password")
            assert "Account settings" in (await click("Sign in"))["observation"]
            await fill("New password","new_password")
            await click("Change password")
            assert "Sign in" in (await t.browse("fresh_session"))["observation"]
            await fill("User","user")
            await fill("Password","new_password")
            assert "Account settings" in (await click("Sign in"))["observation"]
        finally:
            await t.stop()
    with r.preview({"preview":[sys.executable,"site.py","{port}"]},tmp_path,env,str(tmp_path)) as url:
        t = ReviewTools({"checkout":str(tmp_path),"trace":str(trace),"preview":url,"inputs":inputs})
        asyncio.run(verify_flow(t))
    text = trace.read_text()
    assert len(text.splitlines()) == 10
    assert all(v not in text for v in inputs.values())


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
