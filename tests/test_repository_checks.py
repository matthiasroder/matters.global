"""Exercise shared checks through real disposable Git checkouts and processes."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from matters import beads_verify as verifier
from matters import repository_checks as shared


@pytest.fixture
def submission(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    counter, accepted, runtime = [tmp_path / p for p in ("common-count", "accept-count", "runtime")]
    runtime.write_text("environment 1")
    (repo / "common.py").write_text(
        "import pathlib,time\n"
        f"with pathlib.Path({str(counter)!r}).open('a') as f: f.write('common\\n')\n"
        "time.sleep(.15)\nprint('repository checks passed')\n")
    for name in ("a.py", "b.py", "fail.py"):
        (repo / name).write_text(
            "import pathlib\n"
            f"with pathlib.Path({str(accepted)!r}).open('a') as f: f.write({name!r}+'\\n')\n"
            + ("raise SystemExit(1)\n" if name == "fail.py" else "print('acceptance passed')\n"))
    for args in [("init", "-q"), ("add", "."),
                 ("-c", "user.name=Check Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "initial")]:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    job = dict(id="task-a", workspace=str(tmp_path), commit=commit, tests=["a.py"],
               spec=dict(path=str(repo), checks=[[sys.executable, "common.py"]],
                         acceptance_check=[sys.executable, "{test}"],
                         shared_checks=dict(inputs=[str(runtime)])))
    return job, counter, accepted, runtime


def execute(job, name):
    log = Path(job["workspace"]) / (name + ".log")
    return verifier.execute(job, log), log


def lines(path):
    return path.read_text().splitlines() if path.exists() else []


def test_different_tasks_share_common_checks_but_execute_their_own_acceptance(submission):
    job, counter, accepted, _ = submission
    first, _ = execute(job, "first")
    other = deepcopy(job)
    other.update(id="task-b", criterion="a different criterion", tests=["b.py"])
    second, log = execute(other, "second")
    assert first["reused"] is False and second["reused"] is True
    assert first["key"] == second["key"]
    assert lines(counter) == ["common"]
    assert lines(accepted) == ["a.py", "b.py"]
    assert "repository checks passed" in log.read_text()


def test_five_concurrent_tasks_execute_common_checks_once(submission):
    job, counter, accepted, _ = submission
    source = str(Path(verifier.__file__).resolve().parents[1])
    code = ("import json,sys; from pathlib import Path; from matters.beads_verify import execute; "
            "j=json.loads(sys.argv[1]); print(json.dumps(execute(j,Path(sys.argv[2]))))")
    processes = []
    for n in range(5):
        task = dict(job, id=f"task-{n}")
        process = subprocess.Popen([sys.executable, "-c", code, json.dumps(task),
                                    str(Path(job["workspace"]) / f"parallel-{n}.log")],
                                   env={**os.environ, "PYTHONPATH": source},
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        processes.append(process)
    receipts = []
    for process in processes:
        out, err = process.communicate(timeout=30)
        assert process.returncode == 0, err
        receipts.append(json.loads(out))
    assert lines(counter) == ["common"]
    assert len(lines(accepted)) == 5
    assert sum(not r["reused"] for r in receipts) == 1
    assert len({r["key"] for r in receipts}) == 1


@pytest.mark.parametrize("change", ["commit", "command", "timeout", "epoch", "input", "path"])
def test_changed_check_inputs_invalidate_reuse(submission, monkeypatch, change):
    job, counter, _, runtime = submission
    first, _ = execute(job, "first")
    if change == "commit":
        subprocess.run(["git", "-c", "user.name=Check Test", "-c", "user.email=test@example.invalid",
                        "commit", "--allow-empty", "-qm", "new revision"], cwd=job["spec"]["path"], check=True)
        job["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=job["spec"]["path"], text=True).strip()
    elif change == "command":
        job["spec"]["checks"].append([sys.executable, "-c", "print('extra regression check')"])
    elif change == "timeout":
        job["spec"]["timeout_seconds"] = 60
    elif change == "epoch":
        job["spec"]["shared_checks"]["epoch"] = "environment-2"
    elif change == "input":
        before = runtime.stat()
        runtime.write_text("environment 2")
        # Restoring mtime and retaining size does not hide a changed ctime.
        os.utime(runtime, ns=(before.st_atime_ns, before.st_mtime_ns))
    else:
        monkeypatch.setenv("PATH", os.environ["PATH"] + os.pathsep + str(runtime.parent))
    second, _ = execute(job, "second")
    assert first["key"] != second["key"]
    assert second["reused"] is False
    assert lines(counter) == ["common", "common"]


def test_sharing_requires_explicit_environment_inputs(submission):
    job, counter, accepted, _ = submission
    del job["spec"]["shared_checks"]
    assert execute(job, "first")[0] is None
    assert execute(job, "second")[0] is None
    assert len(lines(counter)) == len(lines(accepted)) == 2


@pytest.mark.parametrize("damage", ["json", "log"])
def test_corrupt_receipt_or_log_is_not_reused(submission, damage):
    job, counter, _, _ = submission
    first, _ = execute(job, "first")
    log = Path(first["log"])
    (log if damage == "log" else log.with_name("result.json")).write_text("corrupt")
    second, _ = execute(job, "second")
    assert second["reused"] is False
    assert len(lines(counter)) == 2


def test_failed_checks_do_not_publish_a_passing_receipt(submission):
    job, counter, accepted, _ = submission
    job["spec"]["checks"].append([sys.executable, "-c", "raise SystemExit(1)"])
    for name in ("first", "second"):
        with pytest.raises(ValueError, match="Check exited"):
            execute(job, name)
    assert len(lines(counter)) == 2
    assert not accepted.exists()
    assert not list(verifier.state(Path(job["workspace"])).glob("repository-checks/*/result.json"))


def test_failed_acceptance_preserves_common_checks_but_blocks_that_task(submission):
    job, counter, accepted, _ = submission
    job["tests"] = ["fail.py"]
    with pytest.raises(ValueError, match="Check exited"):
        execute(job, "failed-task")
    job["tests"] = ["a.py"]
    receipt, _ = execute(job, "other-task")
    assert receipt["reused"] is True
    assert lines(counter) == ["common"]
    assert lines(accepted) == ["fail.py", "a.py"]


def test_interrupted_checks_are_executed_again(submission):
    from io import StringIO

    job, _, _, _ = submission
    environment = dict(PATH=os.environ["PATH"], HOME="temporary", TMPDIR="temporary", PYTHONPATH="temporary")
    calls = []

    def interrupted(out):
        calls.append("interrupted")
        out.write("unfinished")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        shared.shared(job, environment, interrupted, StringIO())
    receipt = shared.shared(job, environment, lambda out: calls.append("completed"), StringIO())
    assert receipt["reused"] is False
    assert calls == ["interrupted", "completed"]


def test_inputs_changed_by_checks_are_not_cached(submission):
    job, counter, _, runtime = submission
    job["spec"]["checks"].append([sys.executable, "-c",
                                  f"from pathlib import Path; p=Path({str(runtime)!r}); p.write_text(p.read_text()+'x')"])
    assert execute(job, "first")[0] is None
    assert execute(job, "second")[0] is None
    assert len(lines(counter)) == 2


def test_directory_and_symlink_target_changes_are_detected(tmp_path):
    directory = tmp_path / "environment"
    directory.mkdir()
    target = tmp_path / "tool"
    target.write_text("version one")
    (directory / "link").symlink_to(target)
    first = shared.fingerprint(directory)
    target.write_text("version two")
    assert shared.fingerprint(directory) != first
    (directory / "cycle").symlink_to(directory, target_is_directory=True)
    with pytest.raises(ValueError, match="Cycle"):
        shared.fingerprint(directory)


@pytest.mark.parametrize("cfg", [True, {}, {"inputs": []}, {"inputs": [1]},
                                {"inputs": ["tool"], "epoch": ""}, {"inputs": ["tool"], "unknown": True}])
def test_invalid_sharing_configuration_is_rejected(cfg):
    with pytest.raises(ValueError, match="shared_checks"):
        shared.configuration({"shared_checks": cfg})


def test_shared_checks_do_not_share_review_documentation_or_graph_context(submission, monkeypatch):
    job, counter, accepted, _ = submission
    workspace = Path(job["workspace"])
    calls = dict(review=[], docs=[], context=[])
    jobs = {}
    for ident, test in (("task-a", "a.py"), ("task-b", "b.py")):
        task = dict(job, id=ident, key=ident, gate="gate-" + ident, tests=[test],
                    criterion="accept " + test, targets=[{"state_path": "/graph.json", "matter_id": ident,
                                                         "condition_label": "works"}],
                    reviewer_version=verifier.condition_review.VERSION, docs_version=verifier.documentation.VERSION)
        jobs[ident] = task
        verifier.put(verifier.issue_dir(workspace, ident) / "current.json", task)
    monkeypatch.setattr(verifier, "bd", lambda root, action, ident: [{
        "status": verifier.AWAITING, "acceptance_criteria": jobs[ident]["criterion"],
        "metadata": {"matters_verification": ident, "matters_triage": {"targets": jobs[ident]["targets"]}}}])

    def context(root, targets):
        calls["context"].append(targets)
        return targets

    def review(task, outcome, attempt, contexts):
        calls["review"].append(task["id"])
        return {"report": {"bead": {"verdict": "met"}}}

    def docs(root, task, outcome, attempt, current):
        calls["docs"].append(task["id"])
        return "passed", {"status": "no_edit"}

    for task in jobs.values():
        task["spec"]["documentation"] = {"repo": job["spec"]["path"]}
        verifier.put(verifier.issue_dir(workspace, task["id"]) / "current.json", task)
    monkeypatch.setattr(verifier, "review_context", context)
    monkeypatch.setattr(verifier.condition_review, "independent_review", review)
    monkeypatch.setattr(verifier.condition_review, "require_approval", lambda *args: None)
    monkeypatch.setattr(verifier.documentation, "advance", docs)
    monkeypatch.setattr(verifier, "finish", lambda root, ident, task, outcome, marker, path: outcome)
    for ident in jobs:
        assert verifier.verify(workspace, ident)["state"] == "passed"
    assert lines(counter) == ["common"]
    assert lines(accepted) == ["a.py", "b.py"]
    assert calls["review"] == calls["docs"] == ["task-a", "task-b"]
    assert calls["context"] == [jobs["task-a"]["targets"], jobs["task-b"]["targets"]]
