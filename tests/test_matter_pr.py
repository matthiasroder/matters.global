"""Use actual graphs, commits, branches and a bare remote. Stub only GitHub's PR API."""

import json
import threading
from types import SimpleNamespace

import pytest

from matters import cli, matter_pr as pr, rules
from matters.storage import load_state, save_state


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("MATTERS_PR_HOME", str(tmp_path / "jobs"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    repo, remote, graph = (
        tmp_path / "code",
        tmp_path / "remote.git",
        tmp_path / "graph.json",
    )
    real = pr.command
    real(["git", "init", "-q", "--bare", str(remote)])
    real(["git", "init", "-q", "-b", "main", str(repo)])
    git = lambda *a: pr.git(repo, *a)
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.org")
    (repo / "guide").write_text("initial")
    git("add", "guide")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    git("push", str(remote), "main")
    git("update-ref", "refs/remotes/origin/main", base)
    git("remote", "add", "origin", "https://github.com/acme/demo.git")
    labels = {
        "a": ["Code runs", "Guide works", "Test passes"],
        "b": ["B works", "B tested", "B documented"],
        "old": ["Historic"],
        "personal": ["Something unrelated"],
    }
    save_state(
        set(labels),
        {
            m: [{"label": l, "truth": m == "old"} for l in ls]
            for m, ls in labels.items()
        },
        {("a", "b")},
        path=graph,
    )
    p = SimpleNamespace(
        repo=repo,
        remote=remote,
        graph=graph,
        git=git,
        base=base,
        launched=[],
        prs={},
        created=[],
        wires=[],
        patches=[],
        lose_response=False,
        before_api=None,
    )

    def command(cmd, **kw):
        if cmd[0] == "gh":
            if cmd[1] == "api":
                if p.before_api:
                    p.before_api()
                if "PATCH" in cmd:
                    body = cmd[-1].removeprefix("body=")
                    record = next(
                        v
                        for v in p.prs.values()
                        if v["number"] == int(cmd[-3].split("/")[-1])
                    )
                    record["body"] = body
                    p.patches.append(body)
                    return "{}"
                head = next(x for x in cmd if x.startswith("head=acme:")).split(":", 1)[
                    1
                ]
                return json.dumps([p.prs[head]] if head in p.prs else [])
            assert (
                cmd[1:3] == ["pr", "create"]
                and "--draft" in cmd
                and "--body-file" in cmd
            )
            assert cmd[cmd.index("--repo") + 1] == "github.com/acme/demo"
            head = cmd[cmd.index("--head") + 1]
            sha = pr.git(remote, "rev-parse", "refs/heads/" + head)
            assert head not in p.prs
            p.created.append(head)
            url = "https://github.com/acme/demo/pull/" + str(len(p.prs) + 1)
            p.prs[head] = dict(
                number=len(p.prs) + 1,
                html_url=url,
                state="open",
                body=kw["data"],
                head=dict(ref=head, sha=sha, repo=dict(full_name="acme/demo")),
                base=dict(ref="main"),
            )
            if p.lose_response:
                raise ValueError("lost create response")
            return url
        if cmd[0] == "git" and ("fetch" in cmd or "push" in cmd) and "origin" in cmd:
            p.wires.append(list(cmd))
            cmd = [str(remote) if x == "origin" else x for x in cmd]
        return real(cmd, **kw)

    monkeypatch.setattr(pr, "command", command)
    monkeypatch.setattr(pr, "launch", lambda path, matter: p.launched.append(matter))
    p.enable = lambda **kw: pr.enable(
        graph, repo, "main", kw.pop("no_changes", "note"), **kw
    )
    p.track = lambda m: pr.track(graph, m)
    p.job = lambda m: pr.read(pr.jobfile(graph, m))
    p.mark = lambda m, i, value=True: rules.set_condition_truth(graph, m, str(i), value)
    p.finish = lambda m: [p.mark(m, i) for i in range(1, len(labels[m]) + 1)]

    def code(m):
        j = p.track(m)
        git("switch", j["head"])
        (repo / m).write_text("approved change")
        git("add", "--", m)
        git("commit", "-qm", m)
        sha = git("rev-parse", "HEAD")
        git("switch", "main")
        return sha

    p.code = code
    return p


def test_a_then_b_while_first_pr_still_in_flight(project):
    p = project
    p.enable()
    a = p.code("a")
    p.track("b")
    p.mark("a", 1)
    p.mark("a", 2)
    assert not p.launched
    p.mark("a", 3)
    assert p.launched == ["a"] and p.job("a")["state"] == "queued"
    assert pr.GraphIndex(*load_state(p.graph)).universe == {"b", "personal"}
    entered, release = threading.Event(), threading.Event()

    def slow():
        entered.set()
        assert release.wait(10)

    p.before_api = slow
    t = threading.Thread(target=pr.process, args=(p.graph, "a"))
    t.start()
    try:
        assert entered.wait(5)
        b = p.code("b")
        p.finish("b")
        assert p.job("b")["state"] == "queued" and t.is_alive() and not p.created
    finally:
        release.set()
        t.join(10)
    assert not t.is_alive()
    pr.process(p.graph, "b")
    assert [p.job(m)["state"] for m in "ab"] == ["opened", "opened"]
    assert {v["head"]["sha"] for v in p.prs.values()} == {a, b}
    body = p.prs[p.job("a")["head"]]["body"]
    assert body.count("- [x] ") == 3 and "Code runs" in body
    assert "B works" not in body and "Historic" not in body and str(p.graph) not in body
    assert not pr.reconcile(p.graph)
    assert len(p.created) == 2 and not pr.jobfile(p.graph, "old").exists()


def test_dependent_with_conditions_already_met_waits_for_a(project):
    p = project
    p.enable()
    p.finish("b")
    assert not p.launched
    p.finish("a")
    assert set(p.launched) == {"a", "b"}


@pytest.mark.parametrize("policy", ["note", "skip"])
def test_no_change_does_not_touch_worktree_or_main(project, policy):
    p = project
    p.enable(no_changes=policy)
    (p.repo / "guide").write_text("uncommitted")
    p.finish("a")
    pr.process(p.graph, "a")
    j = p.job("a")
    assert (
        p.git("rev-parse", "HEAD") == p.base
        and p.git("branch", "--show-current") == "main"
    )
    assert (p.repo / "guide").read_text() == "uncommitted"
    if policy == "skip":
        assert j["state"] == "no_changes" and not p.created
    else:
        assert j["state"] == "opened"
        name = pr.git(p.remote, "diff", "--name-only", p.base, j["note_commit"])
        assert name.startswith("docs/matters-completed/a-")
        assert "Code runs" in pr.git(p.remote, "show", j["note_commit"] + ":" + name)
        assert p.git("rev-parse", j["head"]) == p.base


def test_lost_create_reply_reuses_request_and_completion_note(project):
    p = project
    p.enable()
    p.finish("a")
    p.lose_response = True
    pr.process(p.graph, "a")
    j = p.job("a")
    assert j["state"] == "failed" and len(p.created) == 1
    pr.reconcile(p.graph, retry=True)
    pr.process(p.graph, "a")
    assert (
        p.job("a")["state"] == "opened"
        and p.job("a")["note_commit"] == j["note_commit"]
    )
    assert len(p.created) == 1 and not p.patches


def test_existing_open_pr_keeps_human_notes_and_adds_checklist(project):
    p = project
    p.enable()
    sha = p.code("a")
    p.finish("a")
    j = p.job("a")
    head = j["head"]
    p.prs[head] = dict(
        state="open",
        number=4,
        html_url="https://github.com/acme/demo/pull/4",
        head=dict(ref=head, sha=sha, repo=dict(full_name="acme/demo")),
        base=dict(ref="main"),
        body="Human review notes",
    )
    pr.process(p.graph, "a")
    assert p.job("a")["url"].endswith("/4") and not p.created
    assert len(p.patches) == 1 and p.patches[0].startswith("Human review notes\n\n")
    assert p.patches[0].count("- [x] ") == 3


def test_destination_changed_or_matter_reopened_before_delivery(project):
    p = project
    p.enable()
    p.code("a")
    p.finish("a")
    p.git("remote", "set-url", "--push", "origin", "https://github.com/other/demo.git")
    pr.process(p.graph, "a")
    assert p.job("a")["state"] == "failed" and not p.created and not p.wires
    p.git("remote", "set-url", "--push", "origin", "https://github.com/acme/demo.git")
    pr.reconcile(p.graph, retry=True)
    p.mark("a", 2, False)
    pr.process(p.graph, "a")
    assert p.job("a")["state"] == "tracking" and not p.created and not p.wires


def test_mixed_graph_tracks_only_selected_and_never_enrolls_history(project):
    p = project
    p.enable(only_tracked=True)
    p.code("a")
    with pytest.raises(ValueError, match="already complete"):
        p.track("old")
    with pytest.raises(ValueError, match="already bound"):
        pr.track(p.graph, "b", p.job("a")["head"])
    p.finish("personal")
    p.finish("b")
    p.finish("a")
    assert set(p.launched) == {"a"}
    assert not any(pr.jobfile(p.graph, m).exists() for m in ("personal", "b", "old"))


def test_docs_acceptance_uses_owned_work_branch_and_only_verified_commit(project):
    p = project
    p.enable()
    sha = p.code("a")
    j = p.job("a")
    spec = dict(
        path=str(p.repo), documentation=dict(repo=str(p.repo), use_matter_branch=True)
    )
    t = dict(state_path=str(p.graph), matter_id="a")
    assert pr.docs_accept_ref(spec, [t], sha) == "refs/heads/" + j["head"]
    spec["documentation"]["use_matter_branch"] = False
    assert pr.docs_accept_ref(spec, [t], sha) is None
    spec["documentation"]["use_matter_branch"] = True
    assert pr.docs_accept_ref(spec, [{**t, "matter_id": "b"}], sha) is None
    other = p.code("b")
    with pytest.raises(ValueError):
        pr.docs_accept_ref(spec, [t], other)
    with pytest.raises(ValueError, match="Several Matter"):
        pr.docs_accept_ref(spec, [t, {**t, "matter_id": "b"}], sha)


def test_cli_enrollment_and_status(project, capsys):
    p = project
    common = ["--state", str(p.graph)]
    assert cli.main(["pr", "status", *common]) == 0
    assert json.loads(capsys.readouterr().out)["route"] is None
    assert (
        cli.main(["pr", "enable", "--repo", str(p.repo), "--only-tracked", *common])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["only_tracked"]
    assert cli.main(["pr", "track", "a", "--branch", "feature/owned", *common]) == 0
    assert json.loads(capsys.readouterr().out)["head"] == "feature/owned"
    assert cli.main(["pr", "status", *common]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["route"]["github"] == "acme/demo" and len(status["matters"]) == 1
    assert p.enable(only_tracked=True, no_changes="skip")["no_changes"] == "skip"
    assert p.job("a")["no_changes"] == "note" and p.track("b")["no_changes"] == "skip"


def test_network_retry_cannot_silently_publish_later_work(project):
    p = project
    p.enable()
    checked = p.code("a")
    p.finish("a")
    p.git("switch", p.job("a")["head"])
    (p.repo / "later").write_text("unreviewed")
    p.git("add", "later")
    p.git("commit", "-qm", "later change")
    pr.process(p.graph, "a")
    assert p.job("a")["state"] == "failed" and not p.created
    pr.reconcile(p.graph, retry=True)
    pr.process(p.graph, "a")
    assert (
        p.job("a")["code_commit"] == checked
        and p.job("a")["state"] == "failed"
        and not p.created
    )
    p.mark("a", 1, False)
    p.mark("a", 1)
    pr.process(p.graph, "a")
    assert p.job("a")["state"] == "opened" and p.job("a")["code_commit"] == p.git(
        "rev-parse", "HEAD"
    )


def test_launch_starts_detached_worker_and_reads_durable_job(
    project, monkeypatch, tmp_path
):
    import os
    import time

    p = project
    p.enable()
    p.code("a")
    p.finish("a")
    # Use the actual installed-interpreter entry point and OS locks. Deny network in the
    # child by substituting the GitHub CLI so the failed delivery is safe and observable.
    executable = tmp_path / "gh"
    executable.write_text("#!/bin/sh\necho 'test GitHub offline' >&2\nexit 1\n")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    original_launch(p.graph, "a")
    deadline = time.monotonic() + 10
    while p.job("a")["state"] == "queued" and time.monotonic() < deadline:
        time.sleep(0.03)
    assert (
        p.job("a")["state"] == "failed" and "test GitHub offline" in p.job("a")["error"]
    )


original_launch = pr.launch


def test_changes_previously_squashed_into_main_get_only_a_completion_note(project):
    p = project
    p.enable()
    sha = p.code("a")
    head = p.job("a")["head"]
    p.git("push", str(p.remote), head)
    p.git("merge", "--squash", head)
    p.git("commit", "-qm", "accepted earlier")
    (p.repo / "other").write_text("another matter")
    p.git("add", "other")
    p.git("commit", "-qm", "unrelated later work")
    before = p.git("rev-parse", "HEAD")
    p.git("push", str(p.remote), "main")
    p.finish("a")
    pr.process(p.graph, "a")
    j = p.job("a")
    assert j["state"] == "opened"
    assert pr.git(p.remote, "diff", "--name-only", before, j["note_commit"]).startswith(
        "docs/matters-completed/a-"
    )
    assert pr.git(p.remote, "merge-base", j["note_commit"], sha) == sha
