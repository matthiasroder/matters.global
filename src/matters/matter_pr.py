"""Nonblocking, per-Matter GitHub draft pull requests for explicitly enrolled projects."""

import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

from platformdirs import user_state_path

from .graph_index import GraphIndex
from .rules import require_matter_id_syntax
from .storage import load_state, resolve_state_path, state_revision


def git(repo, *args, **kw):
    return command(
        ["git", "-c", "core.hooksPath=/dev/null", "-C", str(repo), *args], **kw
    )


def command(argv, *, data=None, timeout=60):
    p = sp.run(
        argv,
        input=data,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GH_PROMPT_DISABLED": "1"},
    )
    if p.returncode:
        raise ValueError(f"{argv[0]} failed: {(p.stderr or p.stdout).strip()[:900]}")
    return p.stdout.strip()


def home(path):
    identity = hashlib.sha256(os.fsencode(Path(path).resolve())).hexdigest()
    root = Path(
        os.environ.get("MATTERS_PR_HOME")
        or user_state_path("matters") / "pull-requests"
    )
    return root / identity


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(data, out, indent=2)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, path)


def read(path):
    return json.loads(path.read_text())


@contextlib.contextmanager
def lock(path, *, nonblocking=False):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("a") as out:
        try:
            fcntl.flock(out, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        except BlockingIOError:
            yield False
            return
        yield True


def destination(repo):
    # Reject mismatched fetch/push destinations and credentials embedded in URLs.
    urls = {
        git(repo, "remote", "get-url", "--all", "origin"),
        git(repo, "remote", "get-url", "--push", "--all", "origin"),
    }
    names = set()
    for url in urls:
        m = re.fullmatch(
            r"(?:git@github\.com:|https://github\.com/|ssh://git@github\.com/)([\w.-]+)/([\w.-]+?)(?:\.git)?/?",
            url,
        )
        if not m:
            raise ValueError("Completion PRs need an origin on github.com")
        names.add("/".join(m.groups()))
    if len(names) != 1:
        raise ValueError("Git origin fetch and push point to different repositories")
    return names.pop()


def branch(repo, name):
    if not name or name.startswith("-") or name.startswith("refs/") or name == "HEAD":
        raise ValueError("Use a short branch name")
    git(repo, "check-ref-format", "refs/heads/" + name)
    return name


def oid(repo, ref):
    return git(repo, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}")


def ident(m):
    require_matter_id_syntax(m)
    return m


def jobfile(path, m):
    return home(path) / "matters" / ident(m) / "job.json"


def enable(path, repo, base, no_changes, only_tracked=False):
    if not path.is_file():
        raise ValueError("Choose an existing graph")
    repo = str(Path(repo).resolve())
    if Path(git(repo, "rev-parse", "--show-toplevel")).resolve() != Path(repo):
        raise ValueError("Choose the owning repository root")
    base = branch(repo, base)
    base_tip = oid(repo, "refs/remotes/origin/" + base)
    cfg = dict(
        graph=str(path),
        repo=repo,
        github=destination(repo),
        base=base,
        no_changes=no_changes,
        only_tracked=only_tracked,
    )
    with lock(home(path) / "route.lock"):
        f = home(path) / "route.json"
        if f.exists():
            previous = read(f)
            if {**previous, "no_changes": no_changes} != cfg:
                raise ValueError(
                    "Graph already has a different PR route. Preserve its existing requests."
                )
            if previous != cfg:
                save(f, cfg)  # Existing jobs retain their selected publication policy.
        # Baseline on first enrollment. Do not send PRs for the graph's historical completions.
        if not f.exists():
            facts = load_state(path)
            resolved = GraphIndex(*facts).resolved
            save(
                home(path) / "completed.json",
                sorted(m for m in resolved if resolved[m]),
            )
            save(f, cfg)
    return {**cfg, "base_commit": base_tip}


def track(path, m, head=None):
    f = jobfile(path, m)
    cfg = read(home(path) / "route.json")
    if m not in load_state(path)[0]:
        raise ValueError("Matter is absent from the enrolled graph")
    with lock(f.parent / "lock"):
        if f.exists():
            j = read(f)
            if head and head != j["head"]:
                raise ValueError("Matter is already bound to another branch")
            return j
        if m in read(home(path) / "completed.json"):
            raise ValueError("This Matter was already complete before it was tracked")
        for peer in (home(path) / "matters").glob("*/job.json"):
            if head and read(peer)["head"] == head:
                raise ValueError("This branch is already bound to another Matter")
        head = branch(
            cfg["repo"],
            head or f"feature/matter-{m.replace('_', '-')}-{home(path).name[:8]}",
        )
        if head == cfg["base"]:
            raise ValueError("Use a dedicated Matter branch distinct from the PR base")
        # A local work branch is intentionally created without switching the caller's checkout.
        ref = "refs/heads/" + head
        if (
            ref
            not in git(
                cfg["repo"], "for-each-ref", "--format=%(refname)", ref
            ).splitlines()
        ):
            git(
                cfg["repo"],
                "branch",
                "--no-track",
                head,
                "refs/remotes/origin/" + cfg["base"],
            )
        j = {**cfg, "matter": m, "head": head, "state": "tracking"}
        save(f, j)
        return j


def launch(path, m):
    f = jobfile(path, m)
    with (f.parent / "worker.log").open("a") as log:
        sp.Popen(
            [sys.executable, "-m", "matters.matter_pr", str(path), m],
            stdin=sp.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            close_fds=True,
        )


def schedule(path, m, facts, *, retry=False, resolved=None, revision=None):
    f = jobfile(path, m)
    if not f.exists():
        track(path, m)
    with lock(f.parent / "lock"):
        j = read(f)
        if j["state"] in {"opened", "no_changes"}:
            return j
        if resolved is None:
            resolved = GraphIndex(*facts).resolved.get(m, False)
        if not resolved:
            if j["state"] != "tracking":
                j.update(state="tracking")
                save(f, j)
            return j
        if j["state"] == "failed" and not retry:
            return j
        if j["state"] == "tracking":
            commit = oid(j["repo"], "refs/heads/" + j["head"])
            labels = [c["label"] for c in facts[1].get(m, [])]
            if j.get("code_commit") != commit or j.get("conditions") != labels:
                j.pop("note_commit", None)
            j.update(
                state="queued",
                code_commit=commit,
                revision=revision or state_revision(*facts),
                conditions=labels,
            )
            j.pop("error", None)
            save(f, j)
        elif j["state"] == "failed":
            # A network retry may publish only the previously selected commit and conditions.
            j.update(state="queued")
            j.pop("error", None)
            save(f, j)
    with lock(f.parent / "worker.lock", nonblocking=True) as idle:
        pass
    if idle:
        launch(path, m)
    return j


def reconcile(path, *, retry=False):
    """Only queue local work. No GitHub reads, pushes or waits occur on the triage path."""
    root = home(path)
    if not (root / "route.json").is_file():
        return []
    with lock(root / "route.lock"):
        facts = load_state(path)
        done = {m for m, v in GraphIndex(*facts).resolved.items() if v}
        previous = set(read(root / "completed.json"))
        active = {
            f.parent.name
            for f in (root / "matters").glob("*/job.json")
            if read(f)["state"] in {"tracking", "queued", "failed"}
        }
        new = set() if read(root / "route.json")["only_tracked"] else done - previous
        # A newly-created, empty placeholder has no verified work to publish.
        new = {m for m in new if facts[1].get(m) or any(d == m for _, d in facts[2])}
        deferred = set()
        result = []
        candidates = sorted(new | (done & active) | ((previous - done) & active))
        revision = state_revision(*facts) if candidates else None
        for m in candidates:
            try:
                result.append(
                    schedule(
                        path,
                        m,
                        facts,
                        retry=retry,
                        resolved=m in done,
                        revision=revision,
                    )
                )
            except (OSError, ValueError, sp.SubprocessError) as e:
                deferred.add(m)
                print(
                    f"Could not queue {m}: {e}. Run 'matters pr reconcile' after repair.",
                    file=sys.stderr,
                )
        save(root / "completed.json", sorted(done - deferred))
        return result


def after_change(path):
    # The graph save succeeded. A local queue fault must not turn a verified mark into a failure.
    try:
        if (home(path) / "route.json").is_file():
            reconcile(path)
    except (OSError, ValueError, sp.SubprocessError) as e:
        print(
            f"Matters PR handoff deferred. Run 'matters pr reconcile': {e}",
            file=sys.stderr,
        )


def github_api(*args):
    return command(["gh", "api", "--hostname", "github.com", *args], timeout=45)


def existing(j):
    path = f"repos/{j['github']}/pulls"
    owner = j["github"].split("/")[0]
    prs = json.loads(
        github_api(
            "--method",
            "GET",
            path,
            "-f",
            "state=all",
            "-f",
            "head=" + owner + ":" + j["head"],
            "-f",
            "base=" + j["base"],
        )
    )
    for pr in sorted(prs, key=lambda x: x["state"] != "open"):
        if (
            pr["head"]["ref"] == j["head"]
            and pr["base"]["ref"] == j["base"]
            and (pr["head"].get("repo") or {}).get("full_name", "").lower()
            == j["github"].lower()
        ):
            return pr
    return None


def docs_accept_ref(spec, targets, commit):
    """Use a project-approved Matter branch without requiring the final PR to merge first."""
    if (
        not spec["documentation"].get("use_matter_branch")
        or spec["documentation"]["repo"] != spec["path"]
    ):
        return None
    heads = set()
    for t in targets:
        p = Path(t["state_path"])
        if not (home(p) / "route.json").exists():
            continue
        f = jobfile(p, t["matter_id"])
        if not f.is_file():
            continue
        route = read(f)
        if route["repo"] == spec["path"]:
            heads.add("refs/heads/" + route["head"])
    if len(heads) > 1:
        raise ValueError(
            "Several Matter branches own this delivery. Configure an explicit shared documentation acceptance ref."
        )
    if heads:
        ref = heads.pop()
        git(spec["path"], "merge-base", "--is-ancestor", commit, ref)
        return ref
    return None


def summary(j):
    # Keep labels as readable literal text. Prevent Markdown injection and unrequested mentions.
    def literal(label):
        clean = " ".join(label.split())
        return re.sub(r"([\\`*_{}\[\]()<>#+.!|~-])", r"\\\1", clean).replace(
            "@", "@\u200b"
        )

    return (
        "## Completed Matter\n\n`"
        + j["matter"]
        + "`\n\n## Verified conditions\n\n"
        + (
            "\n".join("- [x] " + literal(label) for label in j["conditions"])
            or "All prerequisites are complete. This Matter has no conditions of its own."
        )
        + "\n"
    )


def with_summary(j, old=""):
    key = f"matters-completion-{home(j['graph']).name[:8]}-{j['matter']}"
    start, end = f"<!-- {key} -->", f"<!-- /{key} -->"
    block = start + "\n" + summary(j) + end
    if start in old and end in old.split(start, 1)[1]:
        left, rest = old.split(start, 1)
        return left + block + rest.split(end, 1)[1]
    return (old.rstrip() + "\n\n" if old.strip() else "") + block


def note_commit(j, base):
    # One visible, scoped change for genuinely evidence-only Matters. No graph export or local paths.
    repo = j["repo"]
    with tempfile.TemporaryDirectory(prefix="matters-completion-") as tmp:
        dst = Path(tmp) / "source"
        git(
            repo,
            "clone",
            "--quiet",
            "--no-checkout",
            "--local",
            "--no-hardlinks",
            "--",
            repo,
            str(dst),
        )
        git(dst, "checkout", "--detach", "--quiet", base)
        name = f"docs/matters-completed/{j['matter']}-{home(j['graph']).name[:8]}.md"
        f = dst / name
        if any(p.is_symlink() for p in (f, f.parent, f.parent.parent)) or f.exists():
            raise ValueError(
                "Completion note destination already exists or is a symbolic link"
            )
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(summary(j))
        git(dst, "add", "--", name)
        tree = git(dst, "write-tree")
        parents = ["-p", base]
        if git(dst, "merge-base", base, j["code_commit"]) != j["code_commit"]:
            # Allow fast-forward from an already pushed branch after a project squash-merge.
            parents.extend(["-p", j["code_commit"]])
        sha = git(
            dst,
            "-c",
            "user.name=Matters",
            "-c",
            "user.email=matters@localhost",
            "commit-tree",
            tree,
            *parents,
            "-m",
            "Record completion of " + j["matter"],
        )
        # Store a checkpoint in a private local ref without modifying a developer's branch or files.
        git(
            repo,
            "fetch",
            "--no-tags",
            "--no-write-fetch-head",
            str(dst),
            sha + ":refs/matters/completions/" + sha,
        )
        return sha


def has_changes(repo, base, head):
    if git(repo, "merge-base", base, head) == head or git(
        repo, "rev-parse", base + "^{tree}"
    ) == git(repo, "rev-parse", head + "^{tree}"):
        return False
    # Squashing may have integrated the same edits under different commit IDs.
    # A conflict still belongs in a draft for human review.
    try:
        combined = git(repo, "merge-tree", "--write-tree", base, head)
    except ValueError:
        return True
    return combined != git(repo, "rev-parse", base + "^{tree}")


def ensure_current(j):
    path = Path(j["graph"])
    facts = load_state(path)
    if not path.is_file() or not GraphIndex(*facts).resolved.get(j["matter"]):
        raise ValueError("The Matter is no longer resolved")
    if [c["label"] for c in facts[1].get(j["matter"], [])] != j["conditions"]:
        raise ValueError("The Matter's conditions changed")
    if oid(j["repo"], "refs/heads/" + j["head"]) != j["code_commit"]:
        raise ValueError(
            "The Matter branch changed since completion. Restore the verified tip, or reopen and verify the new work."
        )
    if destination(j["repo"]) != j["github"]:
        raise ValueError("The owning remote changed since enrollment")


def process(path, m):
    f = jobfile(path, m)
    with lock(f.parent / "worker.lock", nonblocking=True) as acquired:
        if not acquired:
            return
        with lock(f.parent / "lock"):
            j = read(f)
        if j["state"] != "queued":
            return

        def persist(**fields):
            with lock(f.parent / "lock"):
                latest = read(f)
                if (
                    latest["state"] != "queued"
                    or latest["code_commit"] != j["code_commit"]
                    or latest["revision"] != j["revision"]
                ):
                    raise ValueError("A newer completion superseded this PR attempt")
                j.update(fields)
                save(f, j)

        try:
            ensure_current(j)
            pr = existing(j)
            if pr and pr["state"] != "open":
                if pr.get("merged_at"):
                    if pr["head"]["sha"] in {
                        j["code_commit"],
                        j.get("note_commit"),
                    } and with_summary(j, pr.get("body") or "") == pr.get("body"):
                        persist(state="opened", url=pr["html_url"])
                        return
                    # A previous delivery that predated resolution isn't our completion PR.
                    pr = None
                else:
                    raise ValueError(
                        "The earlier PR is closed and does not accept this completion. Inspect "
                        + pr["html_url"]
                    )
            repo, base = j["repo"], j["base"]
            git(
                repo,
                "fetch",
                "--no-tags",
                "origin",
                f"refs/heads/{base}:refs/remotes/origin/{base}",
            )
            target = oid(repo, "refs/remotes/origin/" + base)
            head = j["code_commit"]
            if not has_changes(repo, target, head):
                if j["no_changes"] == "skip":
                    persist(
                        state="no_changes", reason="No Matter changes remain to merge"
                    )
                    return
                head = j.get("note_commit") or note_commit(j, target)
                persist(note_commit=head)
            ensure_current(j)
            if not pr or pr["head"]["sha"] != head:
                command(
                    [
                        "git",
                        "-C",
                        repo,
                        "push",
                        "origin",
                        head + ":refs/heads/" + j["head"],
                    ]
                )
            if pr:
                old_body = pr.get("body") or ""
                updated = with_summary(j, old_body)
                if old_body != updated:
                    github_api(
                        "--method",
                        "PATCH",
                        f"repos/{j['github']}/pulls/{pr['number']}",
                        "-f",
                        "body=" + updated,
                    )
                persist(state="opened", url=pr["html_url"])
                return
            ensure_current(j)
            # If the response is lost, the next attempt first looks up the original PR.
            url = command(
                [
                    "gh",
                    "pr",
                    "create",
                    "--repo",
                    "github.com/" + j["github"],
                    "--base",
                    base,
                    "--head",
                    j["head"],
                    "--draft",
                    "--title",
                    "Complete Matter: " + m,
                    "--body-file",
                    "-",
                ],
                data=with_summary(j),
                timeout=45,
            )
            persist(state="opened", url=url)
        except (ValueError, OSError, sp.SubprocessError, KeyError) as exc:
            with lock(f.parent / "lock"):
                latest = read(f)
                if (
                    latest.get("state") == "queued"
                    and latest.get("code_commit") == j["code_commit"]
                    and latest.get("revision") == j["revision"]
                ):
                    latest.update(state="failed", error=str(exc))
                    save(f, latest)

    if read(f)["state"] == "queued":
        launch(path, m)


def parser_args(parser):
    parser.add_argument(
        "operation", choices=["enable", "track", "reconcile", "retry", "status"]
    )
    parser.add_argument("matter", nargs="?")
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--base", default="main")
    parser.add_argument("--branch")
    parser.add_argument(
        "--only-tracked",
        action="store_true",
        help="Publish only explicitly tracked Matters in a mixed graph.",
    )
    parser.add_argument("--no-changes", choices=["note", "skip"], default="note")


def cli(args):
    path = resolve_state_path(args.state).resolve()
    if args.operation == "enable":
        if not args.repo:
            raise ValueError("Supply the owning --repo to enroll this graph")
        result = enable(path, args.repo, args.base, args.no_changes, args.only_tracked)
    elif args.operation == "track":
        if not args.matter:
            raise ValueError("Name the Matter to track")
        with lock(home(path) / "route.lock"):
            result = track(path, args.matter, args.branch)
    elif args.operation in {"retry", "reconcile"}:
        if args.matter:
            if not jobfile(path, args.matter).exists():
                raise ValueError(
                    "Track the Matter first or reconcile the enrolled graph"
                )
            with lock(home(path) / "route.lock"):
                result = schedule(
                    path, args.matter, load_state(path), retry=args.operation == "retry"
                )
        else:
            result = reconcile(path, retry=args.operation == "retry")
    else:
        result = (
            [read(jobfile(path, args.matter))]
            if args.matter
            else {
                "route": read(home(path) / "route.json")
                if (home(path) / "route.json").exists()
                else None,
                "matters": [
                    read(f) for f in sorted((home(path) / "matters").glob("*/job.json"))
                ],
            }
        )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    process(Path(sys.argv[1]), sys.argv[2])
