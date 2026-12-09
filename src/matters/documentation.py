"""Documentation impact, scoped drafting, validation and local Git acceptance."""

import hashlib
import json
import os
import re
import secrets
import subprocess as sp
import tempfile
from contextlib import contextmanager
from pathlib import Path

import jsonschema

from . import condition_review as agent
from .documentation_tools import doc_path, git, safe, tree

VERSION = 1
STOP = {"docs_blocked", "docs_cannot_decide", "docs_needs_acceptance"}
TOOLS = Path(__file__).with_name("documentation_tools.py")
STRING = {"type": "string"}
STRINGS = {"type": "array", "items": STRING}
DECISIONS = ("no_edit", "edit_needed", "cannot_decide")
COMMON = {"key": STRING, "commit": STRING, "docs_commit": STRING, "session_id": STRING}
DECISION = agent.obj(
    dict(
        **COMMON,
        decision={"type": "string", "enum": list(DECISIONS)},
        reason=STRING,
        reader=STRING,
        task=STRING,
        files=STRINGS,
        evidence={
            "type": "array",
            "description": "Only bare doc- IDs returned by this documentation session, one per element. No explanation or other IDs.",
            "items": {"type": "string", "pattern": "^doc-([1-9][0-9]{0,2}|[a-f0-9]{16})$"},
        },
        next_step=STRING,
    )
)
DRAFT = agent.obj(
    dict(
        **COMMON,
        reason=STRING,
        edits={"type": "array", "items": agent.obj({"path": STRING, "old": STRING, "new": STRING})},
    )
)


def revision(repo, ref):
    return (
        git(repo, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
    )


def ancestor(repo, a, b):
    p = sp.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", a, b],
        capture_output=True,
        check=False,
    )
    if p.returncode > 1:
        raise ValueError("Cannot establish revision ancestry")
    return p.returncode == 0


def base_for(repo, commit, specified, earlier=None):
    if specified:
        b = revision(repo, specified)
        if b == commit or not ancestor(repo, b, commit):
            raise ValueError("--base must precede the submitted commit")
        return b
    if earlier and "base" in earlier and ancestor(repo, earlier["commit"], commit):
        return earlier["base"]
    parents = git(repo, "rev-list", "--parents", "-n1", commit).split()
    if len(parents) == 1:
        return git(repo, "hash-object", "-w", "-t", "tree", "--stdin", input=b"").decode().strip()
    for ref in ("refs/remotes/origin/HEAD", "refs/remotes/origin/main", "refs/heads/main"):
        try:
            tip = revision(repo, ref)
        except ValueError:
            continue
        if not ancestor(repo, commit, tip):
            b = git(repo, "merge-base", commit, tip).decode().strip()
            if b and b != commit:
                return b
    raise ValueError("Supply --base with the revision from before work on this Bead began")


def enroll(root, spec):
    cfg = spec.get("documentation", {})
    if not isinstance(cfg, dict) or set(cfg) - {
        "repo",
        "paths",
        "accept_ref",
        "use_matter_branch",
        "checks",
        "guidance",
    }:
        raise ValueError("Invalid documentation configuration")
    repo = str((root / cfg.get("repo", spec["path"])).resolve())
    if Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve() != Path(repo):
        raise ValueError("documentation.repo must be a Git repository root")
    ref = cfg.get("accept_ref")
    if not ref:
        for candidate in ("refs/remotes/origin/HEAD", "refs/heads/main", "refs/heads/master"):
            try:
                revision(repo, candidate)
                ref = candidate
                break
            except ValueError:
                continue
        if not ref:
            # A freshly initialized repository has a named branch before its
            # first commit. A submission will resolve that ref to a real commit.
            ref = git(repo, "symbolic-ref", "HEAD").decode().strip()
    if not ref.startswith(("refs/heads/", "refs/remotes/")):
        raise ValueError("documentation.accept_ref must be a branch or remote-tracking ref")
    git(repo, "check-ref-format", ref)
    try:
        revision(repo, ref)
    except ValueError:
        current = sp.run(["git", "-C", repo, "symbolic-ref", "-q", "HEAD"], capture_output=True, text=True)
        if current.returncode or current.stdout.strip() != ref:
            raise
    paths = cfg.get("paths", ["README.md", "docs"])
    if not isinstance(paths, list) or not paths or not all(safe(p) for p in paths):
        raise ValueError(
            "documentation.paths must contain literal repository-relative files or directories"
        )
    checks = cfg.get("checks", [])
    if not isinstance(checks, list) or not all(
        isinstance(c, list) and c and all(isinstance(a, str) and a for a in c) for c in checks
    ):
        raise ValueError("documentation.checks must be command argument arrays")
    guidance = cfg.get("guidance", "")
    if not isinstance(guidance, str):
        raise TypeError("documentation.guidance must be text")
    if not isinstance(cfg.get("use_matter_branch", False), bool):
        raise TypeError("documentation.use_matter_branch must be boolean")
    return {
        "use_matter_branch": cfg.get("use_matter_branch", False),
        "repo": repo,
        "paths": paths,
        "accept_ref": ref,
        "checks": checks,
        "guidance": guidance,
    }


def changed(repo, base, tip):
    return [
        s.decode(errors="replace")
        for s in git(repo, "diff", "--name-only", "--no-renames", "-z", base, tip).split(b"\0")
        if s
    ]


def docs_tree(cfg, rev):
    return {p: v for p, v in tree(cfg["repo"], rev).items() if doc_path(p, cfg["paths"])}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def snapshot(job):
    cfg = job["spec"]["documentation"]
    repo, commit = cfg["repo"], job["commit"]
    tip = revision(repo, cfg["accept_ref"])
    rev = tip
    if repo == job["spec"]["path"]:
        if ancestor(repo, commit, tip):
            touched = set(changed(repo, job["base"], commit)) & set(changed(repo, commit, tip))
            if any(not doc_path(p, cfg["paths"]) for p in touched):
                raise ValueError(
                    "The accepted branch changed submitted code. Submit the updated work for verification."
                )
        elif ancestor(repo, tip, commit):
            rev = commit
        else:
            common = git(repo, "merge-base", tip, commit).decode().strip()
            if docs_tree(cfg, tip) != docs_tree(cfg, common):
                raise ValueError(
                    "The code and documentation branches diverged. Reconcile the docs and resubmit."
                )
            rev = commit
    return rev, tip, digest(docs_tree(cfg, rev))


def receipts(folder, session_id):
    if not re.fullmatch(r"[a-f0-9]{24}", session_id):
        raise ValueError("Invalid documentation session identifier")
    return folder / session_id


def validate_decision(report, packet, trace):
    try:
        jsonschema.validate(report, DECISION)
    except jsonschema.ValidationError as e:
        raise ValueError(f"Invalid documentation verdict: {e.message[:250]}") from e
    if any(report[k] != packet[k] for k in COMMON):
        raise ValueError("Stale documentation verdict")
    if not report["reason"].strip():
        raise ValueError("Documentation verdict needs a reason")
    ids = report["evidence"]
    if any(i not in trace for i in ids):
        raise ValueError("Unknown documentation observation")
    evidence = [trace[i] for i in ids]
    if report["decision"] == "cannot_decide":
        if not report["next_step"].strip():
            raise ValueError(
                "An undecided reviewer must identify what is missing and who can resolve it"
            )
        return
    if not any(o["scope"] == "docs" for o in evidence):
        raise ValueError("No recorded inspection of the owning documentation")
    existing = set(packet["docs_files"])
    if existing and not any(
        o["scope"] == "docs" and o["action"] in {"read", "search"} for o in evidence
    ):
        raise ValueError("A file list alone cannot establish what existing documentation says")
    for f in report["files"]:
        if not doc_path(f, packet["paths"]):
            raise ValueError("Documentation decision outside configured scope")
        if f in existing and not any(
            o["scope"] == "docs" and o["action"] == "read" and o["path"] == f for o in evidence
        ):
            raise ValueError(f"Missing documentation inspection for {f}")
    if packet.get("phase") == "validate" and report["decision"] == "no_edit":
        for f in packet["expected_files"]:
            if f in existing and not any(
                o["scope"] == "docs" and o["action"] == "read" and o["path"] == f for o in evidence
            ):
                raise ValueError(f"Reviewer did not inspect the edited instructions in {f}")
    if report["decision"] == "edit_needed" and (
        not report["files"] or not report["reader"].strip() or not report["task"].strip()
    ):
        raise ValueError("A documentation edit needs an audience, reader task and destination")


def trace_for(directory):
    path = directory / "observations.jsonl"
    return (
        {o["id"]: o for o in (json.loads(s) for s in path.read_text().splitlines())}
        if path.exists()
        else {}
    )


def session(job, folder, rev, phase, context, *, docs_repo=None):
    from .beads_verify import put

    cfg = job["spec"]["documentation"]
    owner = docs_repo or cfg["repo"]
    ident = secrets.token_hex(12)
    d = receipts(folder, ident)
    d.mkdir(parents=True, mode=0o700)
    docs = [p for p in tree(owner, rev) if doc_path(p, cfg["paths"])]
    request = dict(
        **context,
        phase=phase,
        session_id=ident,
        key=job["key"],
        commit=job["commit"],
        docs_commit=rev,
        base=job["base"],
        paths=cfg["paths"],
        docs_files=docs,
        guidance=cfg["guidance"],
    )
    put(d / "assignment.json", request)
    packet = {
        "trace": str(d / "observations.jsonl"),
        "paths": cfg["paths"],
        "base": job["base"],
        "code": {"repo": job["spec"]["path"], "rev": job["commit"]},
        "docs": {"repo": owner, "rev": rev},
    }
    writer = phase == "write"
    schema = DRAFT if writer else DECISION
    role = agent.tomllib.loads(
        Path(__file__)
        .with_name("documentation-writer.toml" if writer else "documentation-reviewer.toml")
        .read_text()
    )["developer_instructions"]
    with tempfile.TemporaryDirectory(prefix="matters-doc-session-") as tmp:
        control = Path(tmp)
        spec, tools, out = [control / s for s in ("schema.json", "tools.json", "response.json")]
        put(spec, schema)
        put(tools, packet)
        cmd = agent.cli_command(
            control,
            tools,
            out,
            spec,
            role,
            tools_script=TOOLS,
            enabled_tools=["list_files", "read_file", "read_change", "search_docs"],
        )
        with (
            (d / "runner.log").open("w") as log,
            agent.process_group(
                cmd,
                cwd=control,
                stdin=sp.PIPE,
                stdout=sp.DEVNULL,
                stderr=log,
                text=True,
                env={
                    k: os.environ[k]
                    for k in ("PATH", "HOME", "CODEX_HOME", "TMPDIR", "LANG", "USER")
                    if k in os.environ
                },
            ) as proc,
        ):
            proc.communicate(json.dumps(request), timeout=600)
            if proc.returncode or not out.is_file():
                raise ValueError(f"Documentation {phase} unavailable. See {d}/runner.log")
        result = json.loads(out.read_text())
    if writer:
        try:
            jsonschema.validate(result, schema)
        except jsonschema.ValidationError as e:
            raise ValueError("Malformed writer response") from e
        if any(result[k] != request[k] for k in COMMON):
            raise ValueError("Stale documentation draft")
    else:
        validate_decision(result, request, trace_for(d))
    put(d / "result.json", result)
    return result


@contextmanager
def clone(repo, rev):
    with tempfile.TemporaryDirectory(prefix="matters-docs-") as tmp:
        base = Path(tmp).resolve()
        src, home = base / "checkout", base / "home"
        home.mkdir()
        env = {
            "HOME": str(home),
            "TMPDIR": tmp,
            "PATH": os.environ.get("PATH", os.defpath),
            "GIT_CONFIG_NOSYSTEM": "1",
            "PYTHONNOUSERSITE": "1",
            "CI": "1",
            "PYTHONPATH": str(src / "src"),
        }
        git(
            base,
            "clone",
            "--quiet",
            "--no-checkout",
            "--local",
            "--no-hardlinks",
            "--",
            repo,
            str(src),
            env=env,
        )
        git(src, "checkout", "--quiet", "--detach", rev, env=env)
        yield src, env


def apply_edits(src, cfg, decision, edits):
    if not edits:
        raise ValueError("Writer could not prepare an edit")
    entries = tree(src, "HEAD")
    for e in edits:
        path, old, new = e["path"], e["old"], e["new"]
        if path not in decision["files"] or not doc_path(path, cfg["paths"]) or old == new:
            raise ValueError("Writer proposed an unauthorized or empty edit")
        if Path(path).suffix.lower() == ".mdx":
            raise ValueError(
                "MDX may contain executable code. Submit the maintained edit through the project code review."
            )
        f = src / path
        if any(
            p.is_symlink() for p in [f, *f.parents] if p != src and src in p.parents
        ) or not f.resolve().is_relative_to(src):
            raise ValueError("Unsafe documentation path")
        if f.exists():
            if entries.get(path, ("",))[0] != "100644" or not old:
                raise ValueError("Only ordinary non-executable documentation files can be updated")
            text = f.read_bytes().decode()
            if text.count(old) != 1:
                raise ValueError(f"Edit does not uniquely match {path}")
            result = text.replace(old, new, 1)
            if result:
                f.write_bytes(result.encode())
            else:
                f.unlink()
        else:
            if old or not new:
                raise ValueError("Cannot match a missing documentation file")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(new.encode())
    files = sorted({e["path"] for e in edits})
    git(src, "add", "-A", "--", *files)
    git(src, "diff", "--cached", "--check")
    if not git(src, "diff", "--cached", "--name-only"):
        raise ValueError("No effective documentation change")
    git(
        src,
        "-c",
        "user.name=Matters documentation writer",
        "-c",
        "user.email=docs@localhost",
        "-c",
        "commit.gpgSign=false",
        "commit",
        "-qm",
        "Update documentation for verified work",
    )
    return files


def checks(job, owner, rev, folder):
    cfg = job["spec"]["documentation"]
    from contextlib import ExitStack

    logs = []
    with ExitStack() as stack:
        src, env = stack.enter_context(clone(owner, rev))
        code, _ = stack.enter_context(clone(job["spec"]["path"], job["commit"]))
        for i, argv in enumerate(cfg["checks"]):
            args = [
                s.replace("{docs_repo}", cfg["repo"])
                .replace("{repo}", job["spec"]["path"])
                .replace("{code}", str(code))
                for s in argv
            ]
            log = folder / f"check-{secrets.token_hex(8)}-{i}.log"
            with log.open("w") as out:
                p = sp.run(
                    args,
                    cwd=src,
                    env=env,
                    stdout=out,
                    stderr=sp.STDOUT,
                    stdin=sp.DEVNULL,
                    timeout=300,
                    check=False,
                )
            if p.returncode:
                raise ValueError(f"Documentation check failed: {argv[0]}. See {log}")
            logs.append(
                {
                    "command": argv,
                    "log": str(log),
                    "summary": log.read_bytes()[-2000:].decode(errors="replace"),
                }
            )
    return logs


def reviewed(folder, sid, job, phase):
    from .beads_verify import read

    d = receipts(folder, sid)
    req, result = read(d / "assignment.json"), read(d / "result.json")
    if (
        req["key"] != job["key"]
        or req["commit"] != job["commit"]
        or req["phase"] != phase
        or req["session_id"] != sid
    ):
        raise ValueError("Documentation evidence belongs to a different submission")
    validate_decision(result, req, trace_for(d))
    return result


def blob_ids(cfg, repo, rev, files):
    all_files = tree(repo, rev)
    # A symlink, executable or submodule replacing an absent file is not a deletion.
    result = {}
    for f in files:
        if not doc_path(f, cfg["paths"]):
            raise ValueError("Draft is outside documentation scope")
        raw = git(repo, "ls-tree", "-z", rev, "--", f)
        if raw and (f not in all_files or all_files[f][0] != "100644"):
            raise ValueError(f"Unexpected file type for {f}")
        result[f] = all_files.get(f, (None, None))[1]
    return result


def draft_matches(job, draft, rev):
    cfg = job["spec"]["documentation"]
    return blob_ids(cfg, cfg["repo"], rev, draft["files"]) == draft["blobs"]


def expose_draft(cfg, rec, folder, current):
    """Recover a locally prepared proposal without asking the writer to repeat it."""
    from .beads_verify import lock, put

    draft = rec["draft"]
    with lock(folder.parent.parent):
        current()
        if (
            git(cfg["repo"], "for-each-ref", "--format=%(objectname)", draft["ref"]).strip()
            != draft["commit"].encode()
        ):
            git(
                cfg["repo"],
                "fetch",
                "--no-tags",
                "--no-write-fetch-head",
                str(folder / (draft["commit"] + ".bundle")),
                "HEAD:" + draft["ref"],
            )
        rec["status"] = "draft"
        put(folder / "progress.json", rec)
    return "docs_needs_acceptance", rec


def advance(root, job, outcome, attempt, current):
    """Run outside the issue lock. Cache by submission and docs content, never by title."""
    from .beads_verify import put, read, state

    cfg = job["spec"]["documentation"]
    folder = attempt / "documentation"
    folder.mkdir(exist_ok=True)
    pointer = folder / "progress.json"
    rec = read(pointer) if pointer.exists() else {}
    if rec and rec.get("key") != job["key"]:
        raise ValueError("Documentation progress belongs to another submission")
    if outcome.get("docs_receipt_invalid") and rec:
        if rec.get("draft"):
            rec["status"] = "revalidate"
            rec.pop("accepted", None)
        else:
            rec = {}
    rev, tip, stamp = snapshot(job)
    context = {
        "bead": job["id"],
        "title": job.get("title", ""),
        "criterion": job["criterion"],
        "changed_files": [
            p for p in changed(job["spec"]["path"], job["base"], job["commit"]) if safe(p)
        ],
        "verification": outcome["review"]["report"],
        "targets": [
            {k: t.get(k) for k in ("matter_id", "condition_label", "role")} for t in job["targets"]
        ],
    }
    notes_file = folder / "owner-notes.json"
    context["owner_notes"] = read(notes_file) if notes_file.exists() else []
    proof = attempt / ("review-" + context["verification"]["review_id"]) / "observations.jsonl"
    context["implementation_observations"] = [
        json.loads(line) for line in proof.read_text().splitlines()
    ]

    def save():
        current()
        put(pointer, rec)

    draft = rec.get("draft")
    if (
        rec.get("status") in {"accepted", "accepted_equivalent"}
        and rec.get("stamp") == stamp
        and rev == tip
        and ancestor(cfg["repo"], rec["accepted"], tip)
    ):
        return "passed", rec
    if draft and draft_matches(job, draft, tip) and rev == tip:
        if rec.get("accepted") != tip or rec.get("status") != "accepted":
            if tip == draft["commit"] and rec.get("status") == "draft":
                decision = reviewed(folder, rec["validation"], job, "validate")
                if decision["docs_commit"] != tip:
                    raise ValueError("Draft validation refers to a different revision")
                logs = rec["checks"]
            else:
                logs = checks(job, cfg["repo"], tip, folder)
                decision = session(
                    job,
                    folder,
                    tip,
                    "validate",
                    dict(
                        context,
                        impact=rec["impact"],
                        checks=logs,
                        expected_files=draft["files"],
                        purpose="Check the accepted documentation against this approved Bead.",
                    ),
                )
            rec.update(validation=decision["session_id"], accepted_checks=logs)
            if decision["decision"] != "no_edit":
                rec.update(
                    status="cannot_decide",
                    reason=decision["reason"],
                    next_step=decision["next_step"],
                )
                save()
                return "docs_cannot_decide", rec
            rec.update(status="accepted", accepted=tip, stamp=stamp, reason=decision["reason"])
            save()
        return "passed", rec
    if rec.get("stamp") == stamp:
        if rec.get("status") == "no_edit":
            return "passed", rec
        if rec.get("status") == "prepared":
            return expose_draft(cfg, rec, folder, current)
        if rec.get("status") == "draft":
            if (
                not rec.get("shared_with")
                and not git(cfg["repo"], "for-each-ref", draft["ref"]).strip()
            ):
                return expose_draft(cfg, rec, folder, current)
            return "docs_needs_acceptance", rec

    # A changed documentation baseline invalidates an old no-edit decision or conflicting draft.
    # Preserve the old proposal as context when reconsidering a changed accepted branch.
    if rec.get("stamp") != stamp or rec.get("status") not in {"edit_needed"}:
        impact = session(
            job,
            folder,
            rev,
            "impact",
            dict(
                context,
                previous_gap=rec.get("impact") if draft else None,
                previous_proposal=draft.get("files", []) if draft else [],
            ),
        )
        earlier_gap = rec.get("impact", {}).get("decision") == "edit_needed"
        if impact["decision"] == "no_edit" and earlier_gap and rev == tip:
            # A maintainer can merge an equivalent rewrite or squash another Bead's edit.
            logs = checks(job, cfg["repo"], tip, folder)
            v = session(
                job,
                folder,
                tip,
                "validate",
                dict(
                    context,
                    impact=rec["impact"],
                    expected_files=draft["files"] if draft else rec["impact"]["files"],
                    checks=logs,
                ),
            )
            if v["decision"] == "no_edit":
                rec.update(
                    status="accepted_equivalent",
                    accepted=tip,
                    stamp=stamp,
                    validation=v["session_id"],
                    accepted_checks=logs,
                    reason=v["reason"],
                )
                save()
                return "passed", rec
            rec.update(
                status="cannot_decide",
                reason=v["reason"],
                next_step=v["next_step"],
                validation=v["session_id"],
            )
            save()
            return "docs_cannot_decide", rec
        submitted_docs = (
            [p for p in context["changed_files"] if doc_path(p, cfg["paths"])]
            if cfg["repo"] == job["spec"]["path"]
            else []
        )
        check_logs = []
        if impact["decision"] == "no_edit" and submitted_docs:
            check_logs = checks(job, cfg["repo"], rev, folder)
            check = session(
                job,
                folder,
                rev,
                "validate",
                dict(context, impact=impact, expected_files=submitted_docs, checks=check_logs),
            )
            if check["decision"] != "no_edit":
                rec = {
                    "key": job["key"],
                    "code": job["commit"],
                    "base": job["base"],
                    "stamp": stamp,
                    "status": "cannot_decide",
                    "reason": check["reason"],
                    "next_step": check["next_step"] or "Correct the submitted documentation.",
                    "impact": impact,
                    "validation": check["session_id"],
                }
                save()
                return "docs_cannot_decide", rec
        rec = {
            "key": job["key"],
            "code": job["commit"],
            "base": job["base"],
            "repo": cfg["repo"],
            "accept_ref": cfg["accept_ref"],
            "docs_commit": rev,
            "stamp": stamp,
            "status": impact["decision"],
            "reason": impact["reason"],
            "impact": impact,
        }
        if submitted_docs and impact["decision"] == "no_edit":
            rec.update(validation=check["session_id"], checks=check_logs)
        save()
    impact = rec["impact"]
    if impact["decision"] == "cannot_decide":
        return "docs_cannot_decide", rec
    if impact["decision"] == "no_edit":
        return "passed", rec

    # Share an existing current draft if it independently satisfies this Bead as well.
    for other in state(root).glob("issues/*/*/documentation/progress.json"):
        if other == pointer:
            continue
        saved = read(other)
        d = saved.get("draft")
        if (
            saved.get("status") != "draft"
            or saved.get("repo") != cfg["repo"]
            or saved.get("stamp") != stamp
            or not d
            or not set(impact["files"]).issubset(d["files"])
        ):
            continue
        active = other.parents[2] / "current.json"
        if not active.exists() or read(active)["key"] != saved["key"]:
            continue
        try:
            if not draft_matches(job, d, d["commit"]):
                continue
        except ValueError:
            continue
        logs = checks(job, cfg["repo"], d["commit"], folder)
        v = session(
            job,
            folder,
            d["commit"],
            "validate",
            dict(context, impact=impact, expected_files=d["files"], checks=logs),
        )
        if v["decision"] == "no_edit":
            rec.update(
                status="draft",
                draft=d,
                validation=v["session_id"],
                checks=logs,
                shared_with=saved["key"],
            )
            save()
            return "docs_needs_acceptance", rec

    writer = session(job, folder, rev, "write", dict(context, impact=impact))
    with clone(cfg["repo"], rev) as (src, _env):
        if not writer["edits"]:
            raise ValueError(f"Writer could not prepare an edit: {writer['reason']}")
        files = apply_edits(src, cfg, impact, writer["edits"])
        sha = revision(src, "HEAD")
        logs = checks(job, str(src), sha, folder)
        v = session(
            job,
            folder,
            sha,
            "validate",
            dict(context, impact=impact, expected_files=files, checks=logs),
            docs_repo=str(src),
        )
        if v["decision"] != "no_edit":
            rec.update(
                status="cannot_decide",
                validation=v["session_id"],
                reason=v["reason"],
                next_step=v["next_step"],
                writer=writer["session_id"],
            )
            save()
            return "docs_cannot_decide", rec
        current()
        if snapshot(job)[2] != stamp:
            raise ValueError(
                "Documentation changed during writing. Retry against the new revision."
            )
        ref = f"refs/heads/feature/docs-{job['id']}-{job['key'][:8]}-{sha[:8]}"
        blobs = blob_ids(cfg, src, sha, files)
        git(src, "bundle", "create", str(folder / (sha + ".bundle")), "HEAD", "^" + rev)
        rec.update(
            status="prepared",
            writer=writer["session_id"],
            validation=v["session_id"],
            checks=logs,
            draft={"ref": ref, "commit": sha, "files": files, "blobs": blobs},
            next_step=f"Review {ref} in {cfg['repo']}. After acceptance on {cfg['accept_ref']}, resume {job['id']}.",
        )
        save()
    return expose_draft(cfg, rec, folder, current)


def require(job, outcome, attempt):
    from .beads_verify import read

    folder = attempt / "documentation"
    saved = read(folder / "progress.json")
    if (
        saved != outcome.get("documentation")
        or saved.get("key") != job["key"]
        or saved.get("code") != job["commit"]
    ):
        raise ValueError("Missing or stale documentation evidence")
    rev, tip, stamp = snapshot(job)
    if saved["stamp"] != stamp:
        raise ValueError("Documentation changed before closure. Resume for a fresh review.")
    if saved["status"] == "no_edit":
        decision = reviewed(folder, saved["impact"]["session_id"], job, "impact")
        if decision != saved["impact"] or decision["decision"] != "no_edit":
            raise ValueError("Missing no-edit decision")
        if "validation" in saved:
            v = reviewed(folder, saved["validation"], job, "validate")
            if v["decision"] != "no_edit" or v["docs_commit"] != saved["docs_commit"]:
                raise ValueError("Missing validation of submitted documentation")
    elif saved["status"] in ("accepted", "accepted_equivalent"):
        impact = reviewed(folder, saved["impact"]["session_id"], job, "impact")
        if impact != saved["impact"] or impact["decision"] != "edit_needed":
            raise ValueError("Missing original documentation edit decision")
        v = reviewed(folder, saved["validation"], job, "validate")
        if (
            v["decision"] != "no_edit"
            or v["docs_commit"] != saved["accepted"]
            or rev != tip
            or not ancestor(job["spec"]["documentation"]["repo"], saved["accepted"], tip)
        ):
            raise ValueError("No current accepted documentation revision")
    else:
        raise ValueError("Documentation is not complete")
