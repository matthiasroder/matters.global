"""Keep an authorised Codex triage session following its selected graph scope."""

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .engine import truth
from .graph_index import GraphIndex
from .reports import propose_action
from .rules import RuleError, load_state_or_rule_error, require_matter, state_lock
from .storage import resolve_state_path


RUN_FILE_ENV = "MATTERS_FOLLOW_RUN_FILE"
WAIT_MARKER = "[MATTERS_WAITING]"
STOP_MARKER = "[MATTERS_STOPPED]"
REGISTRY = Path(".codex/matters-follow")
WAIT_LABEL = re.compile(
    r"^\[(?:human|external)\]|\b(?:approved|approval (?:received|granted)|"
    r"(?:human|manual) approval)\b", re.IGNORECASE,
)


def workspace_root(directory=None):
    """Find the hook-owning project without changing graph selection."""
    directory = Path(directory or Path.cwd()).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise RuleError("The follow directory must be a directory")
    for root in (directory, *directory.parents):
        if ((root / ".git").exists() or (root / ".matters/project").is_file()
                or (root / ".codex").is_dir()):
            return root
    return directory


def _session_id(explicit=None):
    session = explicit or os.environ.get("CODEX_THREAD_ID") or os.environ.get("CODEX_SESSION_ID")
    if not isinstance(session, str) or not session.strip():
        raise RuleError("Current Codex session is unknown; supply --session-id or use --launch")
    return session


def _run_path(workspace, session):
    if (workspace / ".codex").is_symlink():
        raise RuleError("The follow hook directory must not be a symlink")
    registry = workspace / REGISTRY
    if registry.is_symlink() or (registry.exists() and not registry.is_dir()):
        raise RuleError(f"Expected a regular follow-state directory: {registry}")
    path = registry / (hashlib.sha256(session.encode()).hexdigest() + ".json")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise RuleError(f"Expected a regular follow-state file: {path}")
    return path


def _save_run(path, run):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".follow-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(run, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_run(path):
    run = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(run, dict):
        raise RuleError("Follow state must be a JSON object")
    return run


def _load_scope(state, target):
    matters, conditions, dependencies = load_state_or_rule_error(state)
    if target is not None:
        require_matter(target, matters)
    index = GraphIndex(matters, conditions, dependencies)
    scope = index.ancestors(target) | {target} if target is not None else set(matters)
    return conditions, index, scope


def _guidance(target, state):
    scope = f"target {target!r} and its prerequisites" if target else "the entire selected graph"
    return (
        f"Continue authorised Matters triage for {scope} at {str(state)!r}. "
        "Preserve the user's current instructions, limits, permissions and workspace ownership. "
        "Read `matters unlock --json` and `matters show --json` with this exact graph path. "
        "Continue useful implementation, verification or preparation, including on blocked "
        "Matters: an unresolved prerequisite prevents resolution, not all work. Missing real "
        "inputs need not prevent building and testing independent components with synthetic "
        "data. Keep unproven conditions false. Use the project's Beads and independent "
        "verification gates; never close a software task or mark a condition to escape this loop. "
        "Mark existing conditions true only after verifying the whole condition and current "
        "prerequisites, with `matters mark --expected-revision`. Do not change criteria or "
        "dependencies or infer authority for sending, payment or deployment. A turn need not "
        "make a condition true to advance the work. Before yielding, inspect every remaining "
        "in-scope false condition for useful work, not only the universe. If none can advance, "
        f"explain the exact missing input, access or external event and end with {WAIT_MARKER} "
        "on its own line. On a user stop or pause, detach follow mode and respect that request."
    )


def _new_run(target, state, limit, workspace, session=None, scope=None):
    return {"schema_version": 1, "target": target, "state": str(state),
            "workspace": str(workspace), "session_id": session,
            "scope": sorted(scope) if scope is not None else None,
            "limit": limit, "continuations": 0, "active": True, "status": "running"}


def follow(target, state, limit=None, *, attach=False, launch=False,
           session_id=None, directory=None, all_matters=False, status=False, detach=False):
    """Attach to this chat when available; otherwise launch an explicit CLI session."""
    workspace = workspace_root(directory)
    if status or detach:
        session = _session_id(session_id)
        path = (_event_run_path({"session_id": session, "cwd": str(workspace)})
                if os.environ.get(RUN_FILE_ENV) else _run_path(workspace, session))
        if not path.exists():
            print(json.dumps({"active": False, "status": "not_attached", "session_id": session}))
            return 0
        with state_lock(path):
            run = _read_run(path)
            if run.get("session_id") is not None and run["session_id"] != session:
                raise RuleError("Follow state belongs to another Codex session")
            if detach:
                run.update(active=False, status="stopped", reason="User stopped or paused follow mode")
                _save_run(path, run)
        print(json.dumps({**run, "run_file": str(path)}, ensure_ascii=False))
        return 0
    if (target is None) != bool(all_matters):
        raise RuleError("Choose one target matter or --all for the whole graph")
    if attach and launch:
        raise RuleError("Choose --attach or --launch")
    if launch and session_id is not None:
        raise RuleError("--session-id attaches a current chat; it cannot be combined with --launch")
    if limit is not None and (isinstance(limit, bool) or limit < 1):
        raise RuleError("--max-continuations must be at least 1")
    state = resolve_state_path(state).resolve(strict=True)
    if not state.is_file():
        raise RuleError("The selected graph must be an existing file")
    _, index, scope = _load_scope(state, target)
    resolved = all(index.resolved[m] for m in scope)
    use_current = attach or session_id is not None or (not launch and (
        os.environ.get("CODEX_THREAD_ID") or os.environ.get("CODEX_SESSION_ID")))
    if use_current:
        from .codex_hooks import install_follow_hooks
        session = _session_id(session_id)
        path = _run_path(workspace, session)
        hook = install_follow_hooks(workspace)
        with state_lock(path):
            if path.exists():
                existing = _read_run(path)
                if (existing.get("active") and existing.get("session_id") == session
                        and existing.get("state") == str(state) and existing.get("target") == target):
                    if limit is not None:
                        existing["limit"] = limit
                    existing.setdefault("scope", sorted(scope))
                    run = existing
                else:
                    run = _new_run(target, state, limit, workspace, session, scope)
            else:
                run = _new_run(target, state, limit, workspace, session, scope)
            if resolved:
                run.update(active=False, status="resolved")
            _save_run(path, run)
        print(json.dumps({**run, "run_file": str(path), "hooks_file": hook["hooks_file"],
                          "hook_trust": "Codex must review and trust the configured hooks before they run"},
                         ensure_ascii=False))
        return 0
    if resolved:
        print(f"Matters target {target!r} is already resolved." if target else "All Matters are already resolved.")
        return 0
    codex = shutil.which("codex")
    if codex is None:
        raise RuleError("Codex CLI is required for matters follow; use --attach in an existing Codex chat")
    hook_command = shlex.join([sys.executable, "-m", "matters.cli", "codex-stop"])
    overrides = []
    for event, timeout in [("Stop", 10), ("Interrupt", 3)]:
        overrides += ["-c", f'hooks.{event}=[{{hooks=[{{type="command",'
                      f'command={json.dumps(hook_command)},timeout={timeout}}}]}}]']
    with tempfile.TemporaryDirectory(prefix="matters-follow-") as temporary:
        path = Path(temporary) / "run.json"
        _save_run(path, _new_run(target, state, limit, workspace, scope=scope))
        result = subprocess.run(
            [codex, *overrides, "--", _guidance(target, state)],
            env={**os.environ, "MATTERS_STATE": str(state), RUN_FILE_ENV: str(path)}, check=False,
        )
    return 130 if result.returncode == -2 else result.returncode


def _finish(run, status, reason):
    run.update(active=False, status=status, reason=reason)
    return {"systemMessage": reason}


def _decision(event, run):
    if not run.get("active", True):
        return {}
    if event.get("permission_mode") == "plan":
        return {}
    message = event.get("last_assistant_message") or ""
    lines = message.strip().splitlines()
    if lines[-1:] == [STOP_MARKER]:
        return _finish(run, "stopped", "Matters follow stopped at the user's request.")
    conditions, index, scope = _load_scope(run["state"], run.get("target"))
    if run.get("scope") is not None and set(run["scope"]) != scope:
        return _finish(run, "scope_changed", "Matters scope changed; verify authority and reattach before continuing.")
    if all(index.resolved[m] for m in scope):
        name = f"target {run['target']!r}" if run.get("target") else "graph"
        return _finish(run, "resolved", f"Matters {name} is resolved.")
    candidates = [(m, n, c) for m in sorted(scope)
                  for n, c in enumerate(conditions.get(m, ()), start=1) if not truth(c)]
    candidates.sort(key=lambda item: (
        item[0] not in index.universe,
        bool(WAIT_LABEL.search(item[2]["label"])) or
        propose_action(item[0], item[2]["label"])["mode"] == "needs_human_input",
        item[0], item[1],
    ))
    limit = run.get("limit")
    if limit is not None and run.get("continuations", 0) >= limit:
        return _finish(run, "limit", "Matters reached the explicit continuation limit; unresolved work remains.")
    snapshot = hashlib.sha256(json.dumps(
        [(m, conditions.get(m, []), sorted(index.prerequisites[m])) for m in sorted(scope)],
        sort_keys=True, default=str,
    ).encode()).hexdigest()
    waiting = lines[-1:] == [WAIT_MARKER] and bool("\n".join(lines[:-1]).strip())
    if waiting and run.get("wait_review_snapshot") == snapshot:
        return _finish(run, "waiting", "Matters is waiting: " + "\n".join(lines[:-1]).strip())
    if waiting:
        run["wait_review_snapshot"] = snapshot
        prefix = ("Before yielding, audit the claimed blocker against every remaining condition, "
                  "including useful implementation or preparation on blocked Matters. Explain why "
                  "none can advance; then repeat the waiting marker only for a genuine wait. ")
    else:
        run.pop("wait_review_snapshot", None)
        prefix = ""
    preview = "; ".join(
        f"{m}, condition {n}" + (" (prerequisites unresolved; consider preparation)"
                                  if m not in index.universe else "")
        for m, n, _ in candidates[:8]
    )
    run.update(continuations=run.get("continuations", 0) + 1, active=True, status="running")
    return {"decision": "block", "reason": prefix + f"Remaining work: {preview}. "
            + _guidance(run.get("target"), run["state"])}


def _event_run_path(event):
    if os.environ.get(RUN_FILE_ENV):
        path = Path(os.environ[RUN_FILE_ENV])
        if path.is_symlink():
            raise RuleError("Follow run file must not be a symlink")
        return path
    session = event.get("session_id")
    cwd = event.get("cwd")
    if not isinstance(session, str) or not session or not isinstance(cwd, str):
        return None
    return _run_path(workspace_root(cwd), session)


def stop():
    """Dispatch a session's Stop/Interrupt event without writing graph truth."""
    output = {}
    try:
        event = json.load(sys.stdin)
        if not isinstance(event, dict) or event.get("hook_event_name") not in {"Stop", "Interrupt"}:
            print("{}")
            return
        path = _event_run_path(event)
        if path is not None and path.is_file():
            with state_lock(path):
                run = _read_run(path)
                owner = run.get("session_id")
                if owner is not None and owner != event.get("session_id"):
                    print("{}")
                    return
                if event["hook_event_name"] == "Interrupt":
                    output = _finish(run, "stopped", "Matters follow paused by the user's interruption.")
                else:
                    turn = event.get("turn_id")
                    # A Stop continuation remains in the same Codex turn. Its
                    # turn_id is diagnostic, not a unique hook invocation id.
                    output = _decision(event, run)
                    if turn:
                        run["last_stop_turn"] = turn
                _save_run(path, run)
    except (RuleError, OSError, KeyError, TypeError, ValueError) as error:
        output = {"systemMessage": f"Matters could not check follow mode: {error}"}
    print(json.dumps(output, ensure_ascii=False))
