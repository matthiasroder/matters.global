"""Fresh Codex reviewer, bound evidence, and disposable review environments."""
from contextlib import contextmanager
import hashlib
import json
import os
import re
from pathlib import Path
import secrets
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time
from urllib.request import build_opener, ProxyHandler, HTTPRedirectHandler
from urllib.error import URLError

try:
    import tomllib
except ImportError:
    import tomli as tomllib

ROLE = Path(__file__).with_name("condition-reviewer.toml")
TOOLS = Path(__file__).with_name("condition_review_tools.py")
VERSION = 1
GRADES = ["met", "failed", "unproven"]


def obj(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


STRING = {"type": "string"}
ITEM = {"verdict": {"type": "string", "enum": GRADES}, "finding": STRING,
        "observations": {"type": "array", "items": STRING}, "next_check": STRING}
SCHEMA = obj(dict(commit=STRING, key=STRING, review_id=STRING, bead=obj(ITEM),
                  conditions={"type": "array", "items": obj(dict(target={"type": "integer"}, **ITEM))}))


def validate(report, job, review_id, observations):
    import jsonschema
    try:
        jsonschema.validate(report, SCHEMA)
    except jsonschema.ValidationError as e:
        raise ValueError(f"Invalid reviewer verdict: {e.message[:300]}") from e
    if (report["commit"], report["key"], report["review_id"]) != (job["commit"], job["key"], review_id):
        raise ValueError("Reviewer verdict belongs to another submission or review")
    if sorted(x["target"] for x in report["conditions"]) != list(range(len(job["targets"]))):
        raise ValueError("Reviewer must decide every linked condition exactly once")
    for item in [report["bead"], *report["conditions"]]:
        ids = item["observations"]
        if not item["finding"].strip() or any(i not in observations for i in ids):
            raise ValueError("Reviewer finding or observation reference is invalid")
        if item["verdict"] != "unproven" and not any(observations[i]["kind"] in {
                "source", "experiment", "browser"} for i in ids):
            raise ValueError("Met/failed requires independent, recorded evidence")
        if item["verdict"] != "met" and not item["next_check"].strip():
            raise ValueError("An unmet criterion needs a concrete next check")
    if job.get("surface") == "browser" and report["bead"]["verdict"] == "met":
        if not any(observations[i]["kind"] == "browser" for i in report["bead"]["observations"]):
            raise ValueError("Browser submission lacks a browser observation")
    return report


def config_for(spec):
    cfg = spec.get("review", {})
    if not isinstance(cfg, dict):
        raise ValueError("review must be an object")
    def command(cmd):
        return isinstance(cmd, list) and bool(cmd) and all(isinstance(a, str) and a for a in cmd)
    if "preview" in cfg and (not command(cfg["preview"]) or not any("{port}" in s for s in cfg["preview"])):
        raise ValueError("review.preview must be an argument array containing {port}")
    if not isinstance(cfg.get("experiments", {}), dict) or not all(
            command(c) for c in cfg.get("experiments", {}).values()):
        raise ValueError("review.experiments must map names to commands")
    if not isinstance(cfg.get("inputs", {}), dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in cfg.get("inputs", {}).items()):
        raise ValueError("review.inputs must map names to disposable fixture values")
    return cfg


@contextmanager
def process_group(args, **kw):
    p = sp.Popen(args, start_new_session=True, **kw)
    try:
        yield p
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=2)
            except sp.TimeoutExpired:
                pass
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


@contextmanager
def preview(cfg, checkout, env, repo):
    if not cfg.get("preview"):
        yield ""
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [s.replace("{port}", str(port)).replace("{repo}", repo) for s in cfg["preview"]]
    with process_group(cmd, cwd=checkout, env=env, stdin=sp.DEVNULL, stdout=sp.DEVNULL, stderr=sp.DEVNULL) as p:
        end = time.monotonic() + 20
        opener = build_opener(ProxyHandler({}), NoRedirect())
        while time.monotonic() < end and p.poll() is None:
            try:
                with opener.open(url, timeout=.5):
                    break
            except (OSError, URLError):
                time.sleep(.15)
        else:
            raise ValueError("Disposable preview did not start")
        yield url


def cli_command(control, packet, output, schema, role):
    # Neutral cwd, no project/user tool configuration. No model-controlled shell.
    c = ["codex", "-a", "never", "exec", "--ephemeral", "--ignore-user-config",
         "--ignore-rules", "--sandbox", "read-only", "--skip-git-repo-check", "-C", str(control)]
    for feature in ["shell_tool", "plugins", "apps", "memories", "hooks", "request_permissions_tool"]:
        c += ["--disable", feature]
    for k, v in {"approval_policy": "never", "agents.enabled": False, "skills.include_instructions": False,
                 "web_search": "disabled", "developer_instructions": role,
                 "mcp_servers.review.command": sys.executable,
                 "mcp_servers.review.args": ["-I", str(TOOLS), str(packet)],
                 "mcp_servers.review.required": True,
                 "mcp_servers.review.enabled_tools": ["find_files","inspect_source","experiment","browser"],
                 "mcp_servers.review.default_tools_approval_mode": "approve",
                 "mcp_servers.review.startup_timeout_sec": 30}.items():
        c += ["-c", k + "=" + json.dumps(v)]
    return c + ["--output-schema", str(schema), "-o", str(output), "-"]


def independent_review(job, result, attempt, contexts):
    from .beads_verify import put, run
    from .condition_review_tools import public_file
    cfg = config_for(job["spec"])
    role = tomllib.loads(ROLE.read_text())["developer_instructions"]
    ident = secrets.token_hex(12)
    receipt = attempt / ("review-" + ident)
    receipt.mkdir(mode=0o700)
    repo = job["spec"]["path"]
    with tempfile.TemporaryDirectory(prefix="matters-review-") as tmp:
        base = Path(tmp).resolve()
        checkout, home, control = base / "source", base / "home", base / "control"
        home.mkdir()
        control.mkdir()
        inputs = {k: (secrets.token_urlsafe(24) if v == "{random}" else v) for k,v in cfg.get("inputs", {}).items()}
        env = {"HOME": str(home), "PATH": os.environ.get("PATH", os.defpath), "TMPDIR": tmp,
               "CI": "1", "PYTHONNOUSERSITE": "1", "PYTHONPATH": str(checkout / "src"),
               "GIT_CONFIG_NOSYSTEM": "1"}
        # Preview-specific fixtures never touch the user's account or settings.
        env.update({"REVIEW_FIXTURE_" + k.upper(): v for k,v in inputs.items()})
        run(["git", "-c", "core.hooksPath=/dev/null", "clone", "--quiet", "--no-checkout",
             "--local", "--no-hardlinks", "--", repo, str(checkout)], env=env)
        run(["git", "-C", str(checkout), "-c", "core.hooksPath=/dev/null", "checkout", "--quiet",
             "--detach", job["commit"]], env=env)
        changed = run(["git", "-C", str(checkout), "diff-tree", "--no-commit-id", "--name-only",
                       "--root", "-r", job["commit"]], env=env)
        counts = []
        test_log = Path(result["log"])
        if test_log.is_file():
            with test_log.open("rb") as f:
                f.seek(max(0, test_log.stat().st_size - 24000))
                counts = re.findall(r"\b\d+ (?:passed|failed|skipped|xfailed)\b", f.read().decode(errors="replace"))[-12:]
        key = job["key"]
        with preview(cfg, checkout, env, repo) as url:
            packet = base / "tools.json"
            trace = receipt / "observations.jsonl"
            put(packet, dict(checkout=str(checkout), trace=str(trace), preview=url, inputs=inputs,
                             commands={k: [s.replace("{repo}", repo) for s in cmd]
                                       for k, cmd in cfg.get("experiments", {}).items()}, environment=env))
            request = dict(review_id=ident, key=key, commit=job["commit"], bead=job["id"],
                           title=job.get("title", "")[:300], description=job.get("description", "")[:3000],
                           last_commit_files=[f for f in changed.splitlines() if public_file(f)][:80],
                           criterion=job["criterion"], surface=job.get("surface","auto"),
                           targets=[dict(target=i, matter=t["matter_id"], condition=t["condition_label"],
                                         role=t.get("role"), binding_needs_review="review_needed" in ctx)
                                    for i,(t,ctx) in enumerate(zip(job["targets"],contexts))],
                           automated_checks={"passed": True, "test_summary":counts, "acceptance_tests":job["tests"]},
                           has_disposable_preview=bool(url), fixture_names=list(inputs),
                           experiments=list(cfg.get("experiments", {})))
            schema, out = base / "schema.json", base / "verdict.json"
            put(receipt / "assignment.json", request)
            put(schema, SCHEMA)
            # Do not publish temporary paths, test values or the user's configuration to the model.
            with (receipt / "runner.log").open("w") as log, process_group(
                cli_command(control, packet, out, schema, role), cwd=control, stdin=sp.PIPE,
                stdout=sp.DEVNULL, stderr=log, text=True,
                env={k:os.environ[k] for k in ("PATH","HOME","CODEX_HOME","TMPDIR","LANG","USER") if k in os.environ}
            ) as proc:
                proc.communicate(json.dumps(request), timeout=600)
                if proc.returncode or not out.is_file():
                    raise ValueError(f"Independent reviewer unavailable. See {log.name}")
            observations = {v["id"]: v for v in (json.loads(s) for s in trace.read_text().splitlines())} if trace.exists() else {}
            report = validate(json.loads(out.read_text()), job, ident, observations)
            for item in report["conditions"]:
                if "review_needed" in contexts[item["target"]] and item["verdict"] == "met":
                    raise ValueError("Cannot accept a met verdict for an unavailable or changed binding")
            put(receipt / "verdict.json", report)
            return dict(report=report, evidence=str(receipt), role_sha256=hashlib.sha256(role.encode()).hexdigest())


def require_approval(job, outcome, attempt):
    review = outcome.get("review") or {}
    report = review.get("report", {})
    ident = report.get("review_id", "")
    if len(ident) != 24 or any(c not in "0123456789abcdef" for c in ident):
        raise ValueError("Missing independent approval")
    receipt = attempt / ("review-" + ident)
    original = json.loads((receipt / "verdict.json").read_text())
    if report != original or report["bead"]["verdict"] != "met":
        raise ValueError("No matching independent approval")
    observations = {v["id"]:v for v in (json.loads(s) for s in
                    (receipt / "observations.jsonl").read_text().splitlines())}
    validate(report, job, ident, observations)
