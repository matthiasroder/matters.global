"""Follow-mode regression and real CLI/hook protocol checks on isolated graphs."""

import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from matters import codex_stop
from matters.cli import main


@pytest.fixture(autouse=True)
def isolated_codex_environment(monkeypatch):
    for name in [codex_stop.RUN_FILE_ENV, "CODEX_THREAD_ID", "CODEX_SESSION_ID"]:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def graph(tmp_path, capsys):
    path = tmp_path / "release graph.json"
    assert main(["--state", str(path), "create",
                 "publish (release is approved) > build (build verified)",
                 "publish > notes (checklist written)",
                 "unrelated (something else done)"]) == 0
    capsys.readouterr()
    return path


@pytest.fixture
def stop_event(graph, tmp_path, monkeypatch, capsys):
    run_path = tmp_path / "run.json"
    run_path.write_text(json.dumps({
        "target": "publish", "state": str(graph), "limit": None,
        "continuations": 0, "verified": 0,
    }))
    monkeypatch.setenv(codex_stop.RUN_FILE_ENV, str(run_path))

    def run(**fields):
        event = {"hook_event_name": "Stop", **fields}
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
        capsys.readouterr()
        assert main(["codex-stop"]) == 0
        return json.loads(capsys.readouterr().out)

    return run_path, run


def test_continues_through_prerequisites_and_human_labels_without_graph_writes(graph, stop_event):
    _, run = stop_event
    original = graph.read_bytes()
    first = run(stop_hook_active=False)
    assert first["decision"] == "block"
    assert "build, condition 1" in first["reason"]
    assert "unrelated, condition" not in first["reason"]
    assert graph.read_bytes() == original
    assert main(["--state", str(graph), "mark", "build", "1", "true"]) == 0
    assert run(stop_hook_active=True)["decision"] == "block"
    assert main(["--state", str(graph), "mark", "notes", "1", "true"]) == 0
    assert "publish, condition 1" in run(stop_hook_active=True)["reason"]
    assert main(["--state", str(graph), "mark", "publish", "1", "true"]) == 0
    assert run() == {"systemMessage": "Matters target 'publish' is resolved."}
    assert run() == {}


def test_unverified_preparation_keeps_going_beyond_old_default_limit(graph, stop_event):
    path, run = stop_event
    original = graph.read_bytes()
    for _ in range(20):
        assert run(stop_hook_active=True)["decision"] == "block"
    assert json.loads(path.read_text())["continuations"] == 20
    assert graph.read_bytes() == original
    assert main(["--state", str(graph), "mark", "unrelated", "1", "true"]) == 0
    assert run()["decision"] == "block"


def test_blocked_order_database_preparation_is_included(tmp_path, stop_event):
    path, run = stop_event
    graph = tmp_path / "berau.json"
    assert main(["create", "compare (invoice correlated) > order_database (orders stored durably)",
                 "order_database > intake ([human] representative email approved)",
                 "--state", str(graph)]) == 0
    data = json.loads(path.read_text());data["state"] = str(graph);data["target"] = "compare"
    path.write_text(json.dumps(data))
    original = graph.read_bytes()
    for _ in range(3):
        result = run()
        assert result["decision"] == "block"
        assert "order_database, condition 1 (prerequisites unresolved; consider preparation)" in result["reason"]
        assert "synthetic data" in result["reason"]
    assert graph.read_bytes() == original


def test_wait_requires_a_full_pass_audit_then_yields_without_fabricating_progress(graph, stop_event):
    path, run = stop_event
    reason = "No authorised work or preparation remains; the account owner must provide access."
    first = run(last_assistant_message=reason + "\n[MATTERS_WAITING]\n")
    assert first["decision"] == "block"
    assert "audit the claimed blocker" in first["reason"]
    assert run(last_assistant_message=reason + "\n[MATTERS_WAITING]") == {
        "systemMessage": "Matters is waiting: " + reason}
    assert json.loads(path.read_text())["status"] == "waiting"
    assert run() == {}


def test_bare_wait_marker_cannot_silently_end_execution(graph, stop_event):
    _, run = stop_event
    assert run(last_assistant_message="[MATTERS_WAITING]")["decision"] == "block"


def test_wait_audit_rechecks_changed_scope_facts_not_unrelated_changes(graph, stop_event):
    _, run = stop_event
    message = "Waiting for the missing authorised inputs.\n[MATTERS_WAITING]"
    assert run(last_assistant_message=message)["decision"] == "block"
    assert main(["--state", str(graph), "mark", "build", "1", "true"]) == 0
    assert run(last_assistant_message=message)["decision"] == "block"
    assert main(["--state", str(graph), "mark", "unrelated", "1", "true"]) == 0
    assert "waiting" in run(last_assistant_message=message)["systemMessage"]


def test_explicit_limit_and_plan_mode_are_respected(graph, stop_event):
    path, run = stop_event
    data = json.loads(path.read_text());data["limit"] = 1;path.write_text(json.dumps(data))
    assert run(permission_mode="plan") == {}
    assert run()["decision"] == "block"
    assert "explicit continuation limit" in run()["systemMessage"]
    assert json.loads(path.read_text())["status"] == "limit"


def test_interrupt_and_explicit_stop_deactivate_follow(graph, stop_event):
    path, run = stop_event
    assert "user's interruption" in run(hook_event_name="Interrupt")["systemMessage"]
    assert run() == {}
    data = json.loads(path.read_text());data.update(active=True, status="running");path.write_text(json.dumps(data))
    assert "user's request" in run(last_assistant_message="Stopped as requested.\n[MATTERS_STOPPED]")["systemMessage"]
    assert run() == {}


def test_native_stop_continuations_can_reuse_the_same_turn_id(graph, stop_event):
    path, run = stop_event
    for continuation in range(20):
        assert run(turn_id="turn-one", stop_hook_active=continuation > 0)["decision"] == "block"
    current = json.loads(path.read_text())
    assert current["continuations"] == 20
    assert current["last_stop_turn"] == "turn-one"


def test_follow_launch_has_stop_interrupt_and_unlimited_default(graph, monkeypatch):
    monkeypatch.setattr(codex_stop.shutil, "which", lambda _: "/opt/bin/codex")
    launched = []

    def launch(command, *, env, check):
        assert command[:2] == ["/opt/bin/codex", "-c"]
        for offset, event in [(2, "Stop"), (4, "Interrupt")]:
            spec = tomllib.loads(command[offset])["hooks"][event][0]["hooks"][0]
            assert shlex.split(spec["command"])[1:] == ["-m", "matters.cli", "codex-stop"]
        assert "publish" in command[-1] and str(graph) in command[-1]
        assert env["MATTERS_STATE"] == str(graph.resolve())
        path = Path(env[codex_stop.RUN_FILE_ENV]);config = json.loads(path.read_text())
        assert config["target"] == "publish" and config["limit"] is None
        assert set(config["scope"]) == {"publish", "build", "notes"}
        launched.append(path)
        return codex_stop.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(codex_stop.subprocess, "run", launch)
    assert main(["follow", "publish", "--launch", "--state", str(graph)]) == 0
    assert not launched[0].exists()


def cli(workspace, *arguments, event=None, session="chat-one"):
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    environment.pop(codex_stop.RUN_FILE_ENV, None)
    if session is not None:
        environment["CODEX_THREAD_ID"] = session
    else:
        environment.pop("CODEX_THREAD_ID", None);environment.pop("CODEX_SESSION_ID", None)
    result = subprocess.run([sys.executable, "-m", "matters.cli", *arguments], cwd=workspace,
                            env=environment, input=json.dumps(event) if event else None,
                            text=True, capture_output=True, timeout=30)
    return result


def test_real_cli_attach_hook_dispatch_status_idempotence_and_detach(graph, tmp_path):
    result = cli(tmp_path, "follow", "publish", "--state", str(graph), "--attach")
    assert result.returncode == 0, result.stderr
    attached = json.loads(result.stdout)
    assert attached["active"] and attached["session_id"] == "chat-one" and attached["limit"] is None
    assert "trust" in attached["hook_trust"]
    run_path = Path(attached["run_file"])
    assert run_path.stat().st_mode & 0o777 == 0o600
    event = {"hook_event_name": "Stop", "session_id": "chat-one", "cwd": str(tmp_path), "turn_id": "one"}
    # Execute the actual registered command, not just the decision function.
    hooks = json.loads((tmp_path / ".codex/hooks.json").read_text())
    command = hooks["hooks"]["Stop"][-1]["hooks"][-1]["command"]
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    response = subprocess.run(shlex.split(command), cwd=tmp_path, env=environment,
                              input=json.dumps(event), capture_output=True, text=True, timeout=30)
    assert response.returncode == 0 and json.loads(response.stdout)["decision"] == "block"
    reattached = json.loads(cli(tmp_path, "follow", "publish", "--state", str(graph)).stdout)
    assert reattached["continuations"] == 1
    status = json.loads(cli(tmp_path, "follow", "--status").stdout)
    assert status["target"] == "publish" and status["active"]
    detached = json.loads(cli(tmp_path, "follow", "--detach").stdout)
    assert detached["status"] == "stopped" and not detached["active"]
    assert json.loads(cli(tmp_path, "codex-stop", event=event).stdout) == {}


def test_real_whole_graph_scope_and_session_isolation(graph, tmp_path):
    a = json.loads(cli(tmp_path, "follow", "--all", "--state", str(graph)).stdout)
    b = json.loads(cli(tmp_path, "follow", "publish", "--state", str(graph), session="chat-two").stdout)
    assert a["target"] is None and "unrelated" in a["scope"]
    assert "unrelated" not in b["scope"]
    assert a["run_file"] != b["run_file"]
    event = {"hook_event_name": "Interrupt", "session_id": "chat-two", "cwd": str(tmp_path)}
    assert "interruption" in json.loads(cli(tmp_path, "codex-stop", event=event).stdout)["systemMessage"]
    assert json.loads(cli(tmp_path, "follow", "--status").stdout)["active"]
    event.update(session_id="unattached-session", hook_event_name="Stop")
    assert json.loads(cli(tmp_path, "codex-stop", event=event).stdout) == {}


def test_scope_expansion_does_not_authorise_new_work_implicitly(graph, tmp_path):
    assert cli(tmp_path, "follow", "publish", "--state", str(graph)).returncode == 0
    assert main(["create", "publish > newly_added (new work)", "--state", str(graph)]) == 0
    event = {"hook_event_name": "Stop", "session_id": "chat-one", "cwd": str(tmp_path)}
    assert "scope changed" in json.loads(cli(tmp_path, "codex-stop", event=event).stdout)["systemMessage"]
    assert not json.loads(cli(tmp_path, "follow", "--status").stdout)["active"]


def test_inactive_hook_is_noop_and_does_not_create_project_files(tmp_path):
    event = {"hook_event_name": "Stop", "session_id": "not-attached", "cwd": str(tmp_path)}
    assert json.loads(cli(tmp_path, "codex-stop", event=event).stdout) == {}
    assert not (tmp_path / ".codex").exists()


@pytest.mark.parametrize("arguments", [[], ["publish", "--all"], ["--max-continuations", "0", "publish"]])
def test_scope_or_limit_errors_do_not_install_hooks(graph, tmp_path, arguments):
    result = cli(tmp_path, "follow", *arguments, "--state", str(graph))
    assert result.returncode == 2
    assert not (tmp_path / ".codex").exists()


def test_missing_session_and_missing_graph_fail_without_direct_fallback(graph, tmp_path):
    result = cli(tmp_path, "follow", "publish", "--attach", "--state", str(graph), session=None)
    assert result.returncode == 2 and "session" in result.stderr
    result = cli(tmp_path, "follow", "publish", "--attach", "--state", str(tmp_path / "missing.json"))
    assert result.returncode == 2
    assert not (tmp_path / ".codex").exists()


def test_malformed_hook_input_reports_error_as_json(tmp_path):
    result = subprocess.run([sys.executable, "-m", "matters.cli", "codex-stop"],
                            input="not json", text=True, capture_output=True, timeout=30)
    assert result.returncode == 0
    assert "could not check" in json.loads(result.stdout)["systemMessage"]


def test_corrupt_run_state_is_reported_as_json(graph, stop_event):
    path, run = stop_event
    path.write_text("[]")
    assert "JSON object" in run()["systemMessage"]


def test_launched_session_status_and_detach_use_launch_run_file(graph, stop_event, monkeypatch, capsys):
    path, _ = stop_event
    monkeypatch.setenv("CODEX_THREAD_ID", "launched-chat")
    capsys.readouterr()
    assert main(["follow", "--status"]) == 0
    assert json.loads(capsys.readouterr().out)["run_file"] == str(path)
    assert main(["follow", "--detach"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "stopped"
