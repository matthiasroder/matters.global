"""Read-only acceptance check for a reviewed, live Codex follow attachment.

Supply a pre-Stop probe, the native Codex rollout and the pre-install project
snapshot. This check never invokes the handler or manufactures a Stop event.
It prints only the relevant observations, not the surrounding conversation.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess


def check(args):
    probe = json.loads(args.probe.read_text())
    baseline = probe["baseline"]
    run = json.loads(Path(baseline["run_file"]).read_text())
    assert probe["user_confirmed_hook_review"] is True
    for key in ("state", "target", "session_id", "scope", "workspace", "limit"):
        assert run[key] == baseline[key], f"Changed attachment: {key}"
    assert run["continuations"] >= baseline["continuations"] + args.minimum
    workspace = Path(run["workspace"])
    prefix = '<hook_prompt hook_run_id="stop:'
    source = str(workspace / ".codex/hooks.json")
    hooks = []
    continued = set()
    for number, line in enumerate(args.rollout.open(), 1):
        row = json.loads(line)
        payload = row.get("payload", {})
        if row.get("type") != "response_item" or payload.get("type") != "message":
            continue
        metadata = payload.get("internal_chat_message_metadata_passthrough", {})
        turn = metadata.get("turn_id")
        if payload.get("role") == "assistant" and hooks:
            continued.add(hooks[-1]["line"])
        provenance = metadata.get("content_item_metadata", [])
        native = any(item.get("provenance", {}).get("type") == "harness"
                     and item.get("provenance", {}).get("hook") is True for item in provenance)
        if payload.get("role") != "user" or not native:
            continue
        for item in payload.get("content", []):
            text = item.get("text", "")
            if (text.startswith(prefix) and source + '">' in text
                    and row["timestamp"] > probe["timestamp"]
                    and repr(run["target"]) in text and repr(run["state"]) in text):
                hooks.append({"line": number, "timestamp": row["timestamp"], "turn_id": turn})
    observed = [hook for hook in hooks if hook["line"] in continued]
    assert len(observed) >= args.minimum, "Missing native hook prompts followed by assistant continuation"
    assert run.get("last_stop_turn") in {hook["turn_id"] for hook in observed}

    before = json.loads(args.before.read_text())["before"]
    current = json.loads((workspace / ".codex/hooks.json").read_text())
    original = json.loads(before[".codex/hooks.json"])
    for event, handlers in original["hooks"].items():
        assert current["hooks"][event] == handlers, f"Changed pre-existing hooks: {event}"
    stop = current["hooks"]["Stop"][-1]["hooks"][-1]
    command = shlex.split(stop["command"])
    assert command[1:] == ["-m", "matters.cli", "codex-stop"]
    environment = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
    installed = Path(subprocess.check_output(
        [command[0], "-c", "import matters; print(matters.__file__)"],
        cwd=workspace, env=environment, text=True, timeout=30,
    ).strip()).parent
    root = Path(__file__).resolve().parents[1]
    hashes = {}
    for name in ("cli.py", "codex_stop.py", "codex_hooks.py", "project.py"):
        content = (installed / name).read_bytes()
        assert content == (root / "src/matters" / name).read_bytes(), f"Installed code differs: {name}"
        hashes[name] = hashlib.sha256(content).hexdigest()
    assert ((workspace / ".agents/skills/matters-triage/SKILL.md").read_bytes()
            == (root / "skills/matters-triage/SKILL.md").read_bytes())
    assert (workspace / "AGENTS.md").read_bytes() == (workspace / "CLAUDE.md").read_bytes()
    return {"native_continuations": observed, "persisted_count": run["continuations"],
            "same_native_turn": len({hook["turn_id"] for hook in observed}) == 1,
            "preserved_events": list(original["hooks"]), "installed_module_hashes": hashes,
            "guidance_matches": True, "graph_writes": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "rollout", "before"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--minimum", type=int, default=2)
    arguments = parser.parse_args()
    if arguments.minimum < 1:
        parser.error("--minimum must be at least one")
    print(json.dumps(check(arguments), indent=2))
