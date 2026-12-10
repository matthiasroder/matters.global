"""Opt-in, local verification for trusted Git repositories tracked by Beads."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess as sp
import sys
import tempfile
import time
from xml.etree import ElementTree

from matters import condition_review, documentation, matter_pr, repository_checks

AWAITING = "awaiting_verification"
FILENAME = "beads-verification.json"
SCRIPT = Path(__file__).resolve()
REVIEW_STOPS = {"review_blocked", "review_failed", "review_unproven"}
CHECK_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")


def run(argv, **kwargs):
    result = sp.run(argv, capture_output=True, text=True, **kwargs)
    if result.returncode:
        raise ValueError(f"{argv[0]} failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def bd(root, *args):
    return json.loads(run(["bd", "-C", str(root), *args, "--json"]))


def read(path):
    return json.loads(path.read_text())


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def state(root):
    return root / ".beads" / "matters-verification"


def issue_dir(root, ident):
    if not CHECK_ID.fullmatch(ident):
        raise ValueError("Invalid Bead id")
    return state(root) / "issues" / ident


@contextlib.contextmanager
def lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def install(root):
    where = Path(bd(root, "where")["path"]).resolve()
    if where != root / ".beads":
        raise ValueError(f"Install in the Beads workspace that owns {where}")
    config = read(root / FILENAME)
    config["graphs"] = [str((root / p).resolve()) for p in config.get("graphs", [".matters/matters.json"])]
    if not config.get("repositories"):
        raise ValueError("Enroll at least one repository")
    for name, spec in config["repositories"].items():
        condition_review.config_for(spec)
        repo = (root / spec["path"]).resolve()
        if Path(run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"])).resolve() != repo:
            raise ValueError(f"{name} must name a Git repository root")
        spec["path"] = str(repo)
        spec["documentation"] = documentation.enroll(root, spec)
        checks = spec["checks"]
        acceptance = spec.get("acceptance_check")
        if (not isinstance(checks, list) or not checks or not isinstance(acceptance, list)
                or "{test}" not in acceptance or any(
                    not isinstance(argv, list) or not argv or not all(isinstance(s, str) and s for s in argv)
                    for argv in [*checks, acceptance])):
            raise ValueError(f"{name} needs repository checks and an acceptance_check with a {{test}} argument")
        repository_checks.configuration(spec)
    hook = where / "hooks" / "on_update"
    header = "#!/bin/sh\n# Managed by matters-beads\n"
    if hook.is_symlink() or (hook.exists() and not hook.read_text().startswith(header)):
        raise ValueError(f"Preserving existing hook at {hook}; no changes made")
    with lock(state(root)):
        custom = bd(root, "config", "get", "status.custom")["value"] or ""
        statuses = [s.strip() for s in custom.split(",") if s.strip()]
        if AWAITING not in statuses:
            run(["bd", "-C", str(root), "config", "set", "status.custom", ",".join(statuses + [AWAITING])])
        put(state(root) / "config.json", config)
        hook.parent.mkdir(exist_ok=True)
        cmd = shlex.join([sys.executable, str(SCRIPT), "--workspace", str(root), "event"])
        # The hook is portable and can be tracked. The machine-specific dispatcher
        # and all receipts are local, including in repositories without ignore rules.
        (state(root) / ".gitignore").write_text("*\n")
        dispatcher = state(root) / "dispatch"
        shim = ('helper="$(dirname "$0")/../matters-verification/dispatch"\n'
                '[ -x "$helper" ] || exit 0\nexec "$helper" "$@"\n')
        for path, body in [(dispatcher, "#!/bin/sh\nexec " + cmd + ' "$@"\n'), (hook, header + shim)]:
            with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
                f.write(body)
                os.chmod(f.name, 0o755)
            os.replace(f.name, path)
    return {"installed": str(hook), "repositories": list(config["repositories"])}


def bindings(issue):
    targets = (issue.get("metadata") or {}).get("matters_triage", {}).get("targets")
    if not isinstance(targets, list) or not targets or any(
            not isinstance(t, dict) or not all(isinstance(t.get(k), str) and t[k].strip()
                for k in ("state_path", "matter_id", "condition_label"))
            or not Path(t["state_path"]).is_absolute() for t in targets):
        raise ValueError("Missing linked Matters condition(s) in metadata.matters_triage.targets")
    criterion = issue.get("acceptance_criteria", "").strip()
    if not criterion:
        raise ValueError("Set the Bead's acceptance criterion before submitting")
    return {"criterion": criterion, "targets": targets}


def test_selector(value):
    path = Path(value.split("::", 1)[0])
    if (path.is_absolute() or ".." in path.parts or not path.parts or value[0] in "-@"
            or any(c.isspace() or ord(c) < 32 for c in value)):
        raise ValueError("Use a repository-relative acceptance test, e.g. tests/test_feature.py::test_login")
    return value


def ensure_gate(root, ident, current):
    if current and bd(root, "show", current["gate"])[0]["status"] != "closed":
        return current["gate"]
    title = f"Verify submission for {ident}"
    # A previous invocation may have created the gate and stopped before saving its ID.
    task = bd(root, "show", ident)[0]
    for dep in task.get("dependencies", []):
        if (dep.get("title") == title and dep.get("issue_type") == "gate"
                and dep.get("status") != "closed" and dep.get("dependency_type") == "blocks"):
            return dep["id"]
    return bd(root, "gate", "create", "--type", "human", "--blocks", ident, "--title", title)["id"]


def register(root, args):
    directory = issue_dir(root, args.id)
    config = read(state(root) / "config.json")["repositories"]
    name = args.repo or (next(iter(config)) if len(config) == 1 else None)
    if name not in config:
        raise ValueError(f"Select --repo from {list(config)}")
    spec = config[name]
    sha = run(["git", "-C", spec["path"], "rev-parse", "--verify", "--end-of-options", args.commit + "^{commit}"])
    with lock(directory):
        issue = bd(root, "show", args.id)[0]
        binding = bindings(issue)
        pointer = directory / "current.json"
        earlier = read(pointer) if pointer.exists() else None
        if "documentation" not in spec:
            raise ValueError("Run matters-beads install to load documentation settings")
        branch_ref = matter_pr.docs_accept_ref(spec, binding["targets"], sha)
        if branch_ref:
            spec = {**spec, "documentation": {**spec["documentation"], "accept_ref": branch_ref}}
        base = documentation.base_for(spec["path"],sha,getattr(args,"base",None),earlier)
        details = dict(id=args.id, repo=name, commit=sha, tests=sorted(set(map(test_selector, args.test))),
                       spec=spec, base=base, docs_version=documentation.VERSION, reviewer_version=condition_review.VERSION, **binding)
        key = hashlib.sha256(json.dumps(details, sort_keys=True).encode()).hexdigest()
        current = earlier
        path = directory / key / "result.json"
        if current and current["key"] == key and path.exists():
            previous = read(path)["state"]
            if previous == "closed" and issue["status"] != "closed":
                raise ValueError("This Bead was reopened. Submit a new revision or revised acceptance binding.")
            if previous in documentation.STOP:
                return key
            if previous in REVIEW_STOPS and args.retry:
                saved = read(path)
                saved.pop("review", None)
                saved.pop("review_error", None)
                saved["state"] = "passed"
                put(path, saved)
                return key
            if previous == "failed" and args.retry:
                path.rename(path.with_name(f"failed-{time.time_ns()}.json"))
            else:
                return key
        if issue["status"] not in ("in_progress", AWAITING):
            raise ValueError("Claim the Bead before submitting it for verification")
        gate = ensure_gate(root, args.id, current)
        job = dict(details, gate=gate, key=key, workspace=str(root), title=issue.get("title",""),
                   description=issue.get("description",""))
        put(pointer, job)
        run(["bd", "-C", str(root), "update", args.id, "--if-status", issue["status"],
             "--status", AWAITING, "--set-metadata", f"matters_verification={key}"])
    return key


def matches(issue, job):
    return ((issue.get("metadata") or {}).get("matters_verification") == job["key"]
            and bindings(issue) == {k: job[k] for k in ("criterion", "targets")})


def check_junit(report):
    """For acceptance checks, a skipped/xfail test does not demonstrate the criterion."""
    try:
        cases = ElementTree.parse(report).findall(".//testcase")
    except (OSError, ElementTree.ParseError) as exc:
        raise ValueError(f"Missing or invalid acceptance test report: {exc}") from exc
    if not cases or any(c.find(tag) is not None for c in cases for tag in ("skipped", "failure", "error")):
        raise ValueError("The selected acceptance tests did not all run and pass")


def execute(job, log):
    repo = job["spec"]["path"]
    with tempfile.TemporaryDirectory(prefix="matters-beads-") as tmp, log.open("w") as out:
        checkout, home = Path(tmp).resolve() / "checkout", Path(tmp).resolve() / "home"
        home.mkdir()
        env = {"HOME": str(home), "PATH": os.environ.get("PATH", os.defpath),
               "TMPDIR": tmp, "GIT_CONFIG_NOSYSTEM": "1", "PYTHONNOUSERSITE": "1",
               "PYTHONPATH": str(checkout / "src"), "CI": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        run(["git", "-c", "core.hooksPath=/dev/null", "clone", "--quiet", "--no-checkout",
             "--local", "--no-hardlinks", "--", repo, str(checkout)], env=env)
        run(["git", "-c", "core.hooksPath=/dev/null", "-C", str(checkout), "checkout",
             "--quiet", "--detach", job["commit"]], env=env)
        for test in job["tests"]:
            path = (checkout / test.split("::", 1)[0]).resolve()
            if not path.is_relative_to(checkout) or not path.is_file():
                raise ValueError(f"Acceptance test missing from submitted commit: {test}")
        def commands(items, stream):
            for number, (template, test) in enumerate(items):
                report = Path(tmp) / f"result-{number}.xml"
                literals = {"{python}": sys.executable, "{test}": test}
                argv = [literals.get(s, s.replace("{repo}", repo).replace("{junit}", str(report)))
                        for s in template]
                print("$", shlex.join(argv), file=stream, flush=True)
                result = sp.run(argv, cwd=checkout, env=env, stdin=sp.DEVNULL, stdout=stream,
                                stderr=sp.STDOUT, timeout=job["spec"].get("timeout_seconds", 1800))
                if result.returncode:
                    raise ValueError(f"Check exited {result.returncode}: {shlex.join(argv)} (see {log})")
                if test and any("{junit}" in arg for arg in template):
                    check_junit(report)

        def common(stream):
            commands([(cmd, None) for cmd in job["spec"]["checks"]], stream)

        receipt = None
        if repository_checks.configuration(job["spec"]) is not None:
            receipt = repository_checks.shared(job, env, common, out)
        else:
            common(out)
        commands([(job["spec"]["acceptance_check"], t) for t in job["tests"]], out)
        return receipt


def verify(root, ident, expected=None, *, retry_docs=False, docs_note=None):
    directory = issue_dir(root, ident)
    job = read(directory / "current.json")
    key = job["key"]
    if expected and expected != key:
        raise ValueError("A newer submission replaced this one")
    attempt = directory / key
    path = attempt / "result.json"
    # Serialize identical submissions. A newer commit may register while tests run.
    with lock(attempt):
        outcome = read(path) if path.exists() else {}
        if docs_note is not None:
            if not retry_docs or outcome.get("state") not in {"docs_cannot_decide", "docs_blocked"}:
                raise ValueError("Use --docs-note with resume --retry for a blocked documentation decision")
            note = docs_note.strip()
            if not note or len(note) > 4000:
                raise ValueError("Supply a nonempty documentation note of up to 4000 characters")
            file = attempt / "documentation" / "owner-notes.json"
            notes = read(file) if file.exists() else []
            if note not in notes:
                put(file, [*notes, note])
        if outcome.get("state") in {"docs_cannot_decide", "docs_blocked"} and not retry_docs:
            return outcome
        if outcome.get("state") in REVIEW_STOPS | {"failed", "closed"}:
            return outcome
        issue = bd(root, "show", ident)[0]
        if not matches(issue, job) or issue["status"] not in (AWAITING, "closed"):
            raise ValueError("Submission or criterion changed; submit the current work again")
        marker = f"Verification {key}"
        if issue["status"] == "closed" and (outcome.get("state") != "passed" or
                bd(root, "show", job["gate"])[0].get("close_reason") != marker):
            raise ValueError("Bead was closed outside verification")
        if not outcome:
            try:
                log = attempt / f"checks-{time.time_ns()}.log"
                common_receipt = execute(job, log)
            except (OSError, ValueError, sp.TimeoutExpired) as exc:
                outcome = dict(state="failed", id=ident, commit=job["commit"], error=str(exc),
                               log=str(log))
                put(path, outcome)
                run(["bd", "-C", str(root), "comments", "add", ident,
                     f"Verification failed for {job['commit']}: {exc}"])
                return outcome
            outcome = dict(state="passed", id=ident, commit=job["commit"], log=str(log),
                           criterion=job["criterion"], targets=job["targets"], key=key, tests=job["tests"])
            if common_receipt is not None:
                outcome["repository_checks"] = common_receipt
            put(path, outcome)
        if read(directory / "current.json")["key"] != key:
            raise ValueError("Submission superseded during verification")
        if job.get("reviewer_version") != condition_review.VERSION:
            raise ValueError("The reviewer has changed. Resubmit this open Bead with the current configuration.")
        if not outcome.get("review"):
            try:
                contexts = review_context(root, job["targets"])
                outcome["review"] = condition_review.independent_review(job, outcome, attempt, contexts)
                verdict = outcome["review"]["report"]["bead"]["verdict"]
                outcome["state"] = "passed" if verdict == "met" else "review_" + verdict
            except (OSError, ValueError, ImportError, sp.TimeoutExpired) as exc:
                outcome.update(state="review_blocked", review_error=str(exc))
            with lock(directory):
                if read(directory / "current.json")["key"] != key:
                    raise ValueError("Submission superseded during review")
                put(path, outcome)
                if outcome["state"] != "passed":
                    finding = outcome.get("review_error") or outcome["review"]["report"]["bead"]["finding"]
                    run(["bd", "-C", str(root), "comments", "add", ident,
                         f"Independent review of {job['commit']}: {outcome['state']}. {finding}"])
                    return outcome
        def current():
            if read(directory / "current.json")["key"] != key:
                raise ValueError("Submission superseded during review")

        current()
        if job.get("docs_version") != documentation.VERSION:
            raise ValueError("Resubmit this open Bead with its documentation baseline")
        previous_state = outcome.get("state")
        try:
            condition_review.require_approval(job, outcome, attempt)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            outcome.update(state="review_blocked", review_error=str(exc))
            put(path, outcome)
            return outcome
        try:
            owner = job["spec"]["documentation"]["repo"]
            with lock(state(root) / "docs-locks" / documentation.digest(owner)):
                current()
                outcome["state"], outcome["documentation"] = documentation.advance(
                    root, job, outcome, attempt, current
                )
                outcome.pop("docs_error", None)
                outcome.pop("docs_receipt_invalid", None)
        except (ValueError, KeyError, TypeError, OSError, sp.TimeoutExpired) as exc:
            current()
            outcome.update(state="docs_blocked", docs_error=str(exc))
        with lock(directory):
            current()
            put(path, outcome)
            if outcome["state"] in documentation.STOP:
                if previous_state != outcome["state"]:
                    d = outcome.get("documentation", {})
                    note = (
                        outcome.get("docs_error")
                        or d.get("next_step")
                        or d.get("impact", {}).get("next_step")
                        or d.get("reason")
                    )
                    run(
                        [
                            "bd",
                            "-C",
                            str(root),
                            "comments",
                            "add",
                            ident,
                            f"Documentation {outcome['state']}: {note}",
                        ]
                    )
                return outcome
            return finish(root, ident, job, outcome, marker, path)


def finish(root, ident, job, outcome, marker, path):
    try:
        condition_review.require_approval(job, outcome, path.parent)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        outcome.update(state="review_blocked", review_error=f"Approval evidence unavailable: {exc}")
        put(path, outcome)
        return outcome
    try:
        documentation.require(job, outcome, path.parent)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        outcome.update(state="docs_blocked", docs_error=str(exc), docs_receipt_invalid=True)
        put(path, outcome)
        return outcome
    issue = bd(root, "show", ident)[0]
    if not matches(issue, job) or issue["status"] not in (AWAITING, "closed"):
        raise ValueError("Bead changed during verification; no closure authorised")
    if issue["status"] == "closed" and bd(root, "show", job["gate"])[0].get("close_reason") != marker:
        raise ValueError("Bead was closed outside verification")
    if issue["status"] == AWAITING:
        reason = (
            f"Tests passed and independent reviewer approved {job['commit']}. "
            f"{outcome['review']['report']['bead']['finding']} Evidence: {outcome['review']['evidence']}. "
            f"Documentation {outcome['documentation']['status']}: {outcome['documentation']['reason']}"
        )
        # Store evidence before closing. A crash between bd and the local receipt may repeat the comment.
        if not outcome.get("evidence_recorded"):
            run(["bd", "-C", str(root), "comments", "add", ident, reason])
            outcome["evidence_recorded"] = True
            put(path, outcome)
        # Guarded status update checks other blockers and children. A refusal rolls
        # back the gate resolution too. A 'close' batch verb on the task would
        # bypass that guard, so use it only for our own verification gate.
        issue = bd(root, "show", ident)[0]
        if issue["status"] != AWAITING or not matches(issue, job):
            raise ValueError("Submission changed before closure")
        if not CHECK_ID.fullmatch(job["gate"]):
            raise ValueError("Invalid gate id")
        run(["bd", "-C", str(root), "batch"],
            input=f'close {job["gate"]} "{marker}"\nupdate {ident} status=closed\n')
        if bd(root, "show", ident)[0]["status"] != "closed":
            raise ValueError("Beads did not confirm closure")
    outcome["graph_at_closure"] = review_context(root, job["targets"])
    outcome["state"] = "closed"
    put(path, outcome)
    return outcome


def event(root, ident, kind):
    if kind != "update":
        return
    issue = json.load(sys.stdin)
    if issue.get("id") != ident or issue.get("status") != AWAITING:
        return
    d = issue_dir(root, ident)
    if not (d / "current.json").is_file():
        return
    job = read(d / "current.json")
    if (issue.get("metadata") or {}).get("matters_verification") != job["key"]:
        return
    result = d / job["key"] / "result.json"
    if result.exists() and read(result)["state"] in REVIEW_STOPS | documentation.STOP | {"closed", "failed"}:
        return
    # The Beads hook has a short lifetime. Hand off to a separate process and release stdin.
    with (d / "worker.log").open("a") as out:
        sp.Popen([sys.executable, str(SCRIPT), "--workspace", str(root), "resume", ident],
                 start_new_session=True, stdin=sp.DEVNULL, stdout=out, stderr=out, close_fds=True)


def review_context(root, targets):
    """Read the triggering nodes afresh. Only the triage coordinator can mark conditions."""
    allowed = read(state(root) / "config.json")["graphs"]
    views = []
    for t in targets:
        view = {"matter_id": t["matter_id"], "condition": t["condition_label"]}
        graph = Path(t["state_path"]).resolve()
        try:
            if str(graph) not in allowed or not graph.is_file():
                raise ValueError("Target graph unavailable or not enrolled for automatic reading")
            node = json.loads(run([sys.executable, "-m", "matters.cli", "show", t["matter_id"], "--state", str(graph), "--json"]))
            unlock = json.loads(run([sys.executable, "-m", "matters.cli", "unlock", "--state", str(graph), "--json"]))
            if node["revision"] != unlock["revision"]:
                raise ValueError("Graph changed during review; refresh before marking")
            unresolved = set(unlock["universe"]) | set(unlock["blocked"])
            labels = [c["label"] for c in node["conditions"]]
            view.update(revision=node["revision"], conditions=node["conditions"],
                        unresolved_prerequisites=[p for p in node["prerequisites"] if p in unresolved],
                        matter_resolved=t["matter_id"] not in unresolved)
            if (labels.count(t["condition_label"]) != 1
                    or t.get("observed_condition_labels", labels) != labels
                    or t.get("condition_position", labels.index(t["condition_label"]) + 1)
                    != labels.index(t["condition_label"]) + 1):
                raise ValueError("Original condition binding needs review")
            view["condition_met"] = node["conditions"][labels.index(t["condition_label"])]["truth"]
        except (ValueError, KeyError, OSError) as exc:
            view["review_needed"] = str(exc)
        views.append(view)
    return views


def docs_queue(root, *, reconcile=False):
    """Report current documentation holds. Recheck accepted drafts without re-running code tests."""
    for pointer in sorted(state(root).glob("issues/*/current.json")):
        job = read(pointer)
        path = pointer.parent / job["key"] / "result.json"
        if not path.exists():
            continue
        result = read(path)
        if result.get("state") not in documentation.STOP:
            continue
        if reconcile and result["state"] == "docs_needs_acceptance":
            try:
                result = verify(root, job["id"], expected=job["key"])
            except (ValueError, OSError) as exc:
                yield dict(id=job["id"], state="pending", reason=str(exc))
                continue
        d = result.get("documentation", {})
        yield dict(
            id=job["id"],
            state=result["state"],
            commit=job["commit"],
            docs_repo=d.get("repo"),
            reason=result.get("docs_error") or d.get("reason"),
            next_step=d.get("next_step") or d.get("impact", {}).get("next_step"),
            draft=d.get("draft"),
        )


def pending(root):
    for path in sorted(state(root).glob("issues/*/*/result.json")):
        result = read(path)
        if result["state"] == "closed" and not path.with_name("reviewed.json").exists():
            yield {**result, "current_graph": review_context(root, result["targets"])}


def main(argv=None):
    p = argparse.ArgumentParser(prog="matters-beads", description=__doc__)
    p.add_argument("--workspace", type=Path, default=Path.cwd())
    cmds = p.add_subparsers(dest="action", required=True)
    cmds.add_parser("install", help="Enroll this Beads workspace using beads-verification.json")
    sub = cmds.add_parser("submit", help="Gate, verify and close a linked implementation Bead")
    sub.add_argument("id")
    sub.add_argument("--commit", default="HEAD")
    sub.add_argument("--base", help="Revision before the first change for this Bead")
    sub.add_argument("--retry", action="store_true", help="Explicitly re-run a failed identical submission")
    sub.add_argument("--repo")
    sub.add_argument("--test", action="append", required=True, help="Acceptance test for the full Bead criterion")
    resume = cmds.add_parser("resume", help="Resume a registered submission and check docs acceptance")
    resume.add_argument("id")
    resume.add_argument(
        "--retry", action="store_true", help="Revisit a blocked or undecided documentation review"
    )
    resume.add_argument(
        "--docs-note", help="Point a blocked reviewer to evidence or clarify the reader's task"
    )
    ds = cmds.add_parser("docs-status", help="List documentation holds and local draft branches")
    ds.add_argument("--reconcile",action="store_true",help="Check whether owning projects accepted pending drafts")
    cmds.add_parser("pending", help="List verified Beads whose target conditions need reconciliation")
    ack = cmds.add_parser("reviewed", help="Acknowledge the coordinator's condition review")
    ack.add_argument("id")
    ack.add_argument("--commit", required=True)
    ack.add_argument("--key", help="Submission key if several deliveries share the same commit")
    ack.add_argument("--evidence", required=True)
    hook = cmds.add_parser("event", help=argparse.SUPPRESS)
    hook.add_argument("id")
    hook.add_argument("event")
    args = p.parse_args(argv)
    root = args.workspace.resolve()
    try:
        if args.action == "event":
            event(root, args.id, args.event)
            return 0
        if args.action == "install":
            out = install(root)
        elif args.action == "submit":
            out = verify(root, args.id, expected=register(root, args), retry_docs=args.retry)
        elif args.action == "resume":
            out = verify(root, args.id, retry_docs=args.retry, docs_note=args.docs_note)
        elif args.action == "docs-status":
            out=list(docs_queue(root,reconcile=args.reconcile))
        elif args.action == "pending":
            out = list(pending(root))
        else:
            d = issue_dir(root, args.id)
            with lock(d):
                candidates = [p for p in d.glob("*/result.json")
                              if (not args.key or p.parent.name == args.key)
                              and read(p).get("state") == "closed" and read(p).get("commit") == args.commit]
                if len(candidates) != 1 or not args.evidence.strip():
                    raise ValueError("Specify the verified commit, an unambiguous submission key and review evidence")
                path = candidates[0]
                out = {"commit": args.commit, "review": args.evidence}
                put(path.with_name("reviewed.json"), out)
        print(json.dumps(out, indent=2))
        return 1 if isinstance(out, dict) and out.get("state") in REVIEW_STOPS | documentation.STOP | {"failed"} else 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"matters-beads: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
